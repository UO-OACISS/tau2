---
name: tau-profile-python
description: Profile Python and mpi4py applications with TAU using tau_python, selective JSON event filtering, or the tau Python module. Use when profiling Python scripts or hybrid Python/C/MPI workloads with TAU.
---

# Profiling Python Applications with `tau_python`

Use `tau_python` to profile unmodified Python scripts and `mpi4py` workloads without editing application code.

## 1. Verify Python Support in TAU

Check that TAU was built with Python bindings (`-python3` / `-python=...`; if absent, use the `tau-build-install` skill):

```sh
which tau_python
tau_python -help | grep -- '-T '   # Look for PYTHON (and SERIAL / MPI) tags
```

> **Critical default**: `tau_python` defaults to `-T python,MPI` (**MPI is assumed unless `serial` is specified**). Always pass `-T serial,python` for non-MPI scripts.

Preview library resolution with `-s` before running:

```sh
tau_python -s -T serial,python ./app.py
```

## 2. Run with `tau_python`

### Serial Python Script

```sh
tau_python -T serial,python ./app.py [script args...]
```

### MPI (`mpi4py`) Script

```sh
mpirun -np 4 tau_python -T mpi,python ./cpi.py [script args...]
```

### Selective Filtering (Python 3.12+ / `pstubs`)

To reduce overhead from standard-library or helper calls, pass a JSON filter file:

```sh
tau_python -T serial,python -tau-python-filter=python_event_filter.json ./app.py
```

### Combining with Sampling, I/O, or Memory Tracking

`tau_python` accepts the same runtime interposition flags as `tau_exec`:

```sh
# Combine Python profiling with event-based sampling (captures C/C++ extensions too):
tau_python -T serial,python -ebs ./app.py

# Add POSIX I/O or memory tracking:
tau_python -T serial,python -io -memory ./app.py
```

## 3. Alternative: Direct `tau.run(...)` Wrapper

When launching directly with `python3` (requires TAU built against shared `libpython`):

```sh
TAU_LIB="$(dirname "$(which tau_python)")/../lib"
export PYTHONPATH="$TAU_LIB/bindings-python:$PYTHONPATH"
export LD_LIBRARY_PATH="$TAU_LIB/bindings-python:$LD_LIBRARY_PATH"
python3 -c "import tau, app; tau.run('app.main()')"
```

## 4. Inspect Output & Troubleshoot

- Inspect generated `profile.*` files with `pprof -s -n 20` (see `tau-analyze-profiles`).
- **Interpreter / ABI mismatch**: `tau_python` must match the Python major.minor version TAU was configured against. Run with `-vv` to enable `TAU_VERBOSE=1` and verify which `libpython` and `bindings-python` paths are loaded.
- **High overhead in tight Python loops**: Enable runtime throttling (`TAU_THROTTLE=1`, default) or use `-tau-python-filter=...` to focus on application modules.
