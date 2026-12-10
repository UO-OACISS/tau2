---
name: tau-profile-exec
description: Profile unmodified dynamically linked C, C++, or Fortran executables with TAU using tau_exec (event-based sampling, MPI, OpenMP/OMPT, POSIX I/O, and memory tracking) without recompiling. Use when the user wants quick performance data from an existing binary.
---

# Profiling Unmodified Executables with `tau_exec`

Use `tau_exec` to preload TAU shared libraries into an unmodified, dynamically linked binary. No recompilation is required (though compiling the target with `-g` improves function/line resolution during sampling).

## 1. Discover the Installed TAU Environment

Before running `tau_exec`, check which binaries and configuration tags are installed:

```sh
which tau_exec
tau_exec -help | grep -- '-T '   # Lists exact installed tags (e.g., SERIAL,MPI,OMPT,OPENMP,PAPI,PDT)
```

> **Critical default**: `tau_exec` assumes **MPI** unless `serial` is specified in `-T`. Always pass `-T serial` (or `-T serial,<tags>`) for non-MPI programs to avoid unresolved MPI library errors.

Always preview library resolution with `-s` (dry-run) if unsure which shared library will load:

```sh
tau_exec -s -T serial -ebs ./app
```

## 2. Common Profiling Workflows

### Event-Based Sampling (`-ebs`) — Best Default Starting Point

```sh
# Serial executable:
tau_exec -T serial -ebs ./app [args...]

# MPI executable:
mpirun -np 4 tau_exec -T mpi -ebs ./app [args...]

# Fine-grained sampling controls (optional):
tau_exec -T serial -ebs -ebs_resolution=line -ebs_period=10000 -ebs_unwind ./app
```

- `-ebs_resolution=<file|function|line>` controls symbol granularity.
- `-ebs_source=<counter>` defaults to `itimer`; can be set to a PAPI counter (e.g., `PAPI_TOT_CYC`) if TAU was built with `-papi`.
- `-ebs_unwind` enables callstack unwinding when TAU is configured with libunwind/BFD support.

### OpenMP and Hybrid MPI+OpenMP (`-ompt`)

```sh
export OMP_NUM_THREADS=4
# Optional detail level: basic (default), lowoverhead, or full
export TAU_OMPT_SUPPORT_LEVEL=lowoverhead

# OpenMP only:
tau_exec -T serial,openmp,ompt -ompt ./omp_app

# Hybrid MPI+OpenMP:
mpirun -np 4 tau_exec -T mpi,openmp,ompt -ompt ./hybrid_app
```

### POSIX I/O (`-io`) and Memory Tracking (`-memory`)

```sh
# Wrap POSIX read/write/open/close calls and record bytes/bandwidth:
mpirun -np 4 tau_exec -T mpi -io ./io_app

# Track heap allocation/deallocation and leaks:
tau_exec -T serial -memory ./mem_app

# Periodic resident memory footprint alongside sampling:
TAU_TRACK_MEMORY_FOOTPRINT=1 tau_exec -T serial -ebs ./mem_app
```

Flags can be combined (e.g., `tau_exec -T mpi,ompt -ompt -ebs -io ./app`). Use `--` to separate `tau_exec` options from executable flags when needed: `tau_exec -T serial -ebs -- ./app -v`.

## 3. Output & Next Steps

- Profiles are written as `profile.<node>.<context>.<thread>` in the current directory (or `PROFILEDIR` if set).
- Inspect results immediately with `pprof -s -n 20` (see the `tau-analyze-profiles` skill).

## 4. Troubleshooting

- **Wrong library or missing symbol**: Run with `-s` to inspect `LD_PRELOAD` and `LD_LIBRARY_PATH`, and verify the `-T` tags match the installed `shared<config>` directories under `<tau_root>/<arch>/lib/`. If the required tags (e.g., `SERIAL`, `MPI`, `OMPT`) are not installed, use the `tau-build-install` skill.
- **Runtime diagnostics**: Pass `-v` for `tau_exec` launcher messages, or `-vv` to also enable `TAU_VERBOSE=1` inside the TAU runtime.
- **Static binaries**: `tau_exec` relies on `LD_PRELOAD` and does not intercept statically linked executables; use the `tau-compile-instrument` skill instead.
