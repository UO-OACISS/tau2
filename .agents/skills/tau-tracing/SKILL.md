---
name: tau-tracing
description: Collect, merge, and convert TAU event traces (TAU_TRACE=1) for timeline visualization in Jumpshot (SLOG2), Perfetto web UI (TAU_TRACE_FORMAT=perfetto), or Vampir (OTF2). Use when the user needs time-ordered event timelines alongside MPI, OpenMP, Python, I/O, or compiler-instrumented runs.
---

# Collecting and Converting TAU Event Traces

Use TAU event tracing (`TAU_TRACE=1`) to capture time-ordered event entry/exit timelines and MPI communications. Tracing composes with nearly every TAU collection workflow (compiler wrappers, `tau_exec` for MPI/OMPT/I/O/memory, `tau_python`) **except event-based sampling (`-ebs`)**, because valid traces require exact event entry/exit timestamps.

> **Important runtime interactions**: Setting `TAU_TRACE=1` automatically disables `TAU_SAMPLING`, `TAU_CALLPATH`, and `TAU_COMPENSATE`, and disables profile writing unless `TAU_PROFILE=1` is also set.

## 1. Choose a Trace Format

| Format | `TAU_TRACE_FORMAT` | Prerequisite | Output & Viewer |
|---|---|---|---|
| **Native TAU → SLOG2** *(default, free)* | `tau` (default) | Any TAU build | `tautrace.*.trc` + `events.*.edf` → merge & convert to `.slog2` → **Jumpshot** (bundled) |
| **Perfetto** *(direct, free)* | `perfetto` | TAU built with `-perfetto` | `tau.perfetto.gz` (merged from `tau.rank_*.perfetto`) → **https://ui.perfetto.dev/** |
| **OTF2** *(optional)* | `otf2` | TAU built with `-otf=<dir>` or `-otf=download` | `traces.otf2` + `traces.def` + `traces/` → **Vampir** (commercial/licensed) |

Set `TRACEDIR` (defaults to `.`) to keep trace files in a dedicated directory (and `PROFILEDIR` if `TAU_PROFILE=1` is also enabled):

```sh
mkdir -p traces
export TRACEDIR="$PWD/traces"
```

## 2. Standard Free Workflow A: Native TAU Trace → SLOG2 (Jumpshot)

Works with every TAU configuration without extra configure dependencies:

```sh
export TAU_TRACE=1
# Run with any non-sampling TAU collection mode, e.g.:
mpirun -np 4 ./instrumented_app
# Or without recompiling:
# mpirun -np 4 tau_exec -T mpi ./app

# 1. Merge per-rank/thread traces into tau.trc and tau.edf:
tau_treemerge.pl

# 2. Convert to SLOG2 for Jumpshot:
tau2slog2 tau.trc tau.edf -o app.slog2

# 3. Open in the bundled Jumpshot viewer:
jumpshot app.slog2
```

Useful post-merge conversions from `tau.trc` + `tau.edf`:
- **Chrome/Perfetto JSON** (when TAU was not built with `-perfetto`): `tau_trace2json tau.trc tau.edf -chrome -ignoreatomic -o trace.json`
- **Reconstruct TAU profiles**: `trace2profile tau.trc tau.edf`

## 3. Standard Free Workflow B: Direct Perfetto Output

Requires a TAU build configured with `-perfetto` (no post-run merge tool needed):

```sh
export TAU_TRACE=1
export TAU_TRACE_FORMAT=perfetto
mpirun -np 4 ./instrumented_app
# Open the generated tau.perfetto.gz directly at https://ui.perfetto.dev/
```

If TAU prints a Perfetto data-loss warning at exit, increase `TAU_PERFETTO_BUFFER_SIZE` (KB) or decrease `TAU_PERFETTO_FLUSH_PERIOD` (ms).

## 4. Optional Workflow C: OTF2 Output (Vampir)

For users with access to Vampir (requires `-otf=<dir>` or `-otf=download`):

```sh
export TAU_TRACE=1
export TAU_TRACE_FORMAT=otf2
mpirun -np 4 ./instrumented_app
vampir traces.otf2
```

Alternatively, convert an already-merged native trace with `tau2otf2 tau.trc tau.edf app`.

## 5. Controlling Trace Size & Troubleshooting

- **Large trace files**: Traces grow with event count. Keep runtime throttling enabled (`TAU_THROTTLE=1`, default) and apply a `select.tau` exclude list for high-frequency routines (see `tau-compile-instrument`).
- **Missing `tau.trc` / `tau.edf`**: Always run `tau_treemerge.pl` inside the `TRACEDIR` containing `tautrace.*.trc` and `events.*.edf` before invoking `tau2slog2` (remove stale `tau.trc`/`tau.edf` from prior runs first).
- **Verifying format support**: Run with `TAU_VERBOSE=1` (or `tau_exec -vv`) to confirm the active `TAU_TRACE_FORMAT` and `TRACEDIR`. If `-perfetto` or `-otf` support is not installed, use the `tau-build-install` skill.
