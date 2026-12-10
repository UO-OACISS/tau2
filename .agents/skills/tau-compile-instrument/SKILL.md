---
name: tau-compile-instrument
description: Build and instrument C, C++, or Fortran applications with TAU compiler wrappers (tau_cc.sh, tau_cxx.sh, tau_f90.sh), configure TAU_MAKEFILE and TAU_OPTIONS, choose compiler-based (-optCompInst), PDT, or SALT instrumentation, and control overhead with throttling and selective instrumentation.
---

# Instrumenting Builds with TAU Compiler Wrappers

Use TAU's compiler wrappers (`tau_cc.sh`, `tau_cxx.sh`, `tau_f90.sh`, `tau_f77.sh`) when you need full routine-level timing, selective instrumentation, or static-binary support.

## 1. Select `TAU_MAKEFILE`

Inspect available TAU stub Makefiles before building:

```sh
ls "$(dirname "$(which tau_cc.sh)")/../lib"/Makefile.tau*
```

Pick the stub matching your application's parallel model and desired features (e.g., `Makefile.tau` for serial, `Makefile.tau-mpi` for MPI, `Makefile.tau-ompt-mpi-openmp` for hybrid MPI+OpenMP, `Makefile.tau-papi-mpi-pdt` for PAPI+PDT). If no matching stub is installed, use the `tau-build-install` skill.

```sh
export TAU_MAKEFILE=/path/to/tau/<arch>/lib/Makefile.tau-mpi
```

Verify the underlying compiler and link flags without compiling anything:

```sh
tau_cc.sh -tau:showcompiler
tau_cc.sh -tau:showlibs
```

## 2. Choose an Instrumentation Method

> **Automation rule**: Always include **`-optNoRevert`** in `TAU_OPTIONS` when running in scripts, CI, or agentic shells. Without `-optNoRevert` (or `-optRevert`), a failed instrumentation/compile step blocks waiting for `Press Enter to continue`.

### Option A: Compiler-Based Instrumentation (`-optCompInst`) — Recommended Default

Requires no external parser (works without PDT):

```sh
export TAU_OPTIONS='-optCompInst -optVerbose -optNoRevert'
make CC=tau_cc.sh CXX=tau_cxx.sh F90=tau_f90.sh
```

- If TAU was built with its LLVM pass plugin, `tau_compiler.sh` uses the pass plugin automatically for LLVM compilers (and strips `-finstrument-functions*`).
- For CMake projects: `CC=tau_cc.sh CXX=tau_cxx.sh FC=tau_f90.sh cmake -B build`.

### Option B: Source-Based Instrumentation (PDT or SALT)

- **PDT** (requires a `Makefile.tau*-pdt*` stub): Default when `-optCompInst` is omitted:
  ```sh
  export TAU_MAKEFILE=/path/to/tau/<arch>/lib/Makefile.tau-mpi-pdt
  export TAU_OPTIONS='-optVerbose -optNoRevert'
  make CC=tau_cc.sh CXX=tau_cxx.sh F90=tau_f90.sh
  ```
- **SALT** (LLVM-based source-to-source alternative to PDT):
  ```sh
  export TAU_OPTIONS='-optSaltInst -optVerbose -optNoRevert'
  # Optional: -optSaltParser=<tool> (default: saltfm), -optSaltConfigFile=<file.yaml>
  make CC=tau_cc.sh CXX=tau_cxx.sh
  ```

## 3. Control Instrumentation Overhead

### Runtime Throttling (Enabled by Default)

TAU automatically disables timers for tiny, high-frequency routines at runtime (`TAU_THROTTLE=1`, defaults: >100,000 calls and <10 µs/call). Adjust thresholds as needed:

```sh
export TAU_THROTTLE=1
export TAU_THROTTLE_NUMCALLS=50000
export TAU_THROTTLE_PERCALL=20
```

### Compile-Time Selective Instrumentation (`select.tau`)

Create a `select.tau` file (`#` is the routine wildcard; `*` is the file wildcard; exclude beats include):

```text
BEGIN_EXCLUDE_LIST
void small_helper#
int getter#
END_EXCLUDE_LIST

BEGIN_FILE_EXCLUDE_LIST
*third_party*
END_FILE_EXCLUDE_LIST
```

Pass it via `TAU_OPTIONS`:

```sh
export TAU_OPTIONS='-optCompInst -optTauSelectFile=select.tau -optNoRevert'
make CXX=tau_cxx.sh
```

> **Compiler caveat**: Clang/LLVM compilers reject GCC's `-finstrument-functions-exclude-*-list` flags; compile-time function exclude lists apply to GCC, TAU's LLVM pass plugin, PDT, or SALT.

## 4. Run and Inspect

Run the instrumented executable normally (`./app` or `mpirun -np 4 ./app`), then inspect `profile.*` with `pprof -s` (see `tau-analyze-profiles`).

## 5. Troubleshooting

- **Inspect full wrapper command**: Add `-optVerbose` to `TAU_OPTIONS` or run `tau_cc.sh -tau:show ...`.
- **Keep intermediate files for debugging**: Add `-optKeepFiles` to `TAU_OPTIONS` (clean up `*.inst.*` / `*.pdb` afterward).
- **Revert automatically on parse failure**: Use `-optRevert` instead of `-optNoRevert` if you want TAU to fall back to uninstrumented compilation for files that fail source parsing.
