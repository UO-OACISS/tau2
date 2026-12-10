---
name: tau-analyze-profiles
description: Inspect, filter, sort, and package TAU profile data using pprof and paraprof, and collect PAPI hardware performance counters via TAU_METRICS. Use after a TAU profiling run or when setting up hardware counter metrics.
---

# Analyzing TAU Profiles and Collecting PAPI Metrics

Use `pprof` for fast, scriptable CLI inspection of TAU profile files (`profile.<node>.<context>.<thread>`), `paraprof` for packaging and GUI analysis, and `TAU_METRICS` to collect PAPI hardware counters.

## 1. Inspect Profiles with `pprof` (CLI)

> **Note**: `pprof` does not accept `--help`; passing `-h` prints usage and exits with an invalid-option status.

```sh
# Summary across all MPI ranks/threads, top 20 routines by inclusive time (default sort):
pprof -s -n 20

# Sort by exclusive time (-m) or call count (-c):
pprof -s -m -n 20
pprof -s -c -n 20

# Inspect a specific MPI rank (e.g., rank 0) with full location metadata:
pprof -a 0

# Numeric milliseconds only (suppress hh:mm:ss:mmm formatting for easier parsing):
pprof -s -p -n 20

# List all profiled function names and exit:
pprof -l

# Read profiles from another directory without cd-ing:
pprof -s -f /path/to/profile_dir/profile
```

### Reading `pprof` Columns

- **`%Time`**: Percentage of total inclusive time.
- **`Exclusive msec`**: Time spent directly inside the function (excluding callees).
- **`Inclusive total msec`**: Time spent inside the function plus all callees.
- **`#Call`**: Number of invocations.
- **`#Subrs`**: Number of instrumented subroutine calls made by this function.
- **`Inclusive usec/call`**: Average inclusive microseconds per call.
- **User Events (bottom section)**: Atomic counters such as POSIX I/O bytes/bandwidth, memory footprint/allocations, and MPI message sizes (`NumSamples`, `MaxValue`, `MinValue`, `MeanValue`, `Std. Dev.`).

## 2. Package Profiles for Sharing or ParaProf GUI

Bundle multi-rank `profile.*` files (or `MULTI__*` metric directories) into a single portable `.ppk` archive:

```sh
paraprof --pack app.ppk
# Open in GUI (locally or after copying to desktop):
paraprof app.ppk
```

For headless/CLI comparison between two runs, TAU also ships `tau_diff.py` and `tau_prof2json.py` in `<arch>/bin/`.

## 3. Collecting Hardware Counters with PAPI (`TAU_METRICS`)

Requires a TAU configuration built with `-papi=<dir>` (look for `PAPI` in `tau_exec -help` or `Makefile.tau*-papi*`; if absent, use the `tau-build-install` skill).

1. **Check available events on the target CPU** (availability varies by microarchitecture):
   ```sh
   papi_avail
   ```
2. **Set `TAU_METRICS`** to a colon-separated list starting with `TIME`:
   ```sh
   export TAU_METRICS=TIME:PAPI_TOT_CYC:PAPI_L3_TCM
   mpirun -np 4 tau_exec -T mpi,papi -ebs ./app
   ```
   - `PAPI_FP_INS` is unavailable on many modern CPUs; prefer `PAPI_FP_OPS`, `PAPI_DP_OPS`, `PAPI_TOT_CYC`, `PAPI_TOT_INS`, or verified native events from `papi_avail` / `papi_native_avail`.
3. **Inspect multi-metric output**:
   - Multi-metric runs write one `MULTI__<METRIC>` directory per counter (e.g., `MULTI__TIME/`, `MULTI__PAPI_TOT_CYC/`).
   - Run `pprof -s` inside a specific `MULTI__<METRIC>` directory (or `pprof -s -f MULTI__PAPI_TOT_CYC/profile`), or package all metrics together with `paraprof --pack papi.ppk` from the parent directory.
   - If you request more counters than hardware registers support, enable multiplexing with `export TAU_PAPI_MULTIPLEXING=1`.
