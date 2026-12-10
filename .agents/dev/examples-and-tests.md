# Examples and regression tests

## `examples/` as executable documentation

`examples/` is a feature/configuration matrix, not a uniform CI suite. Many directories require specific compilers, MPI, PDT, GPU SDKs, or platform flags. `examples/README` covers core examples; inspect each directory's local `Makefile` and `README` and match it to an installed `Makefile.tau<options>` stub.

| Feature family | Representative directories |
|---|---|
| Core API & manual instrumentation | `api/`, `instrument/`, `marker/`, `userevent/`, `profilercreate/` |
| Compiler/source instrumentation | `taucompiler/`, `autoinstrument/`, `cinstrument/`, `pdt_inlining/`, `selective/`, `selective_instrumentation/`, `loops/`, `salt-fm/` |
| MPI, threads, OpenMP | `pi/`, `mpi_thread/`, `openmpi/`, `mpitrace/`, `communicators/`, `mpi_comm_spawn/`, `threads/`, `cthreads/`, `openmp/`, `ompt_test/` |
| Languages & ML/HPC frameworks | `fortran/`, `f90/`, `python/`, `julia/`, `java/`, `cython-c-wrapper/`, `mpi4py-c++-f90/`, `pyspark/`, `pytorch/`, `tensorflow/`, `horovod/`, `chapel/`, `charm/`, `caf/`, `upc/` |
| Accelerators & hardware | `gpu/`, `openacc/`, `nccl/`, `kokkos/`, `starpu/`, `mic/`, `numa/`, `power/` |
| Wrappers & memory | `iowrappers/`, `wrap/`, `wrapsuite/`, `tau_wrap/`, `gomp_wrapper/`, `syscall/`, `memory/`, `malloc/`, `memoryleakdetect/` |
| Profiles, traces, metadata | `traceinput/`, `tracewriter/`, `javatracewriter/`, `multicounter/`, `metadata/`, `callpath/`, `phase/`, `timerphase/`, `mapping/` |
| Plugins & external integrations | `plugin/`, `null_plugin/`, `sos/`, `beacon/`, `caliper/`, `apex/`, `perfstubs/`, `score-p/`, `gptl/`, `gpi/`, `shmem/` |
| Runtime edge cases | `dyninst*/`, `dso/`, `fork/`, `recycle_threads/`, `throttling/`, `headroom/`, `load_balance_benchmark/`, `workflow_consolidation/` |

Use the smallest matching example as a behavioral fixture. When intentionally changing a public API, wrapper CLI, or integration contract, update the corresponding example.

## Regression and validation entry points

- **`tests/programs/`**: Compact buildbot regression set. `tests/programs/Makefile` iterates over `PROGRAMS` (defaults to all matching dirs when unset). Host/compiler environments live in `tests/configs/*.settings`—do not source arbitrary host settings files just to inspect them, as they may load modules or mutate environment state.
- **`tests/bin/buildbot.sh <compiler> <configure|build|test|clean> <config>`**: Host/config-driven automation targeting `tests/programs/`. Review the target `.settings` file before running.
- **`tests/bin/doall.sh`**: Loops across many compilers/configurations and deletes the in-tree `x86_64` architecture directory first—run only for dedicated multi-configuration sweeps.
- **`./tau_validate`**: Integration validator checking installed `Makefile.tau*` stubs against selected examples (supports `--html`, `--timeout`, `--tag`). Requires prior build/install state.
- **Root targets**: `make tests` builds only the small `EXAMPLES` subset in root `Makefile` (not `tests/programs/`); `make validate` invokes `./tau_validate --html --timeout 180 $(CONFIG_ARCH) > results.html`.

## Targeted testing discipline

- Pick the narrowest fixture for the subsystem changed (single example dir, `plugins/testplugins/`, `tests/programs/<prog>`, or `taudb_c_api` tests).
- For optional features, verify both feature-enabled and feature-disabled builds, as well as any existing compatibility branch alongside the new path.
- Pass `TAU_OPTIONS="-optNoRevert"` (or `-optRevert`) when running compiler-wrapper tests non-interactively.
