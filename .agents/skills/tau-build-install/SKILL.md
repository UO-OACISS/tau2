---
name: tau-build-install
description: Configure, build, install, and verify TAU from source for a target system (compilers, MPI, OpenMP/OMPT, PAPI, PDT/SALT, Python, Perfetto/OTF2 tracing, BFD/libunwind, and GPU backends). Use when TAU is not pre-installed or when adding a new TAU configuration stub to an existing installation.
---

# Configuring, Building, and Installing TAU

TAU uses a single `./configure` command that combines compiler selection, parallel runtimes, symbol/unwind libraries, metrics, trace backends, language bindings, and GPU SDKs into one configuration stub (`Makefile.tau<options>`) and matching libraries. Multiple configurations can coexist cleanly in the same installation prefix.

## 1. Check Existing Installations First

Before building from source, check whether a suitable TAU configuration is already installed:

```sh
which tau_exec
tau_exec -help | grep -- '-T '                          # Installed runtime tags
ls "$(dirname "$(which tau_exec)")/../lib"/Makefile.tau* # Installed compiler-wrapper stubs
```

If an HPC site provides TAU via modules or Spack/E4S (`module avail tau`, `spack find tau`), prefer checking those before compiling from scratch.

## 2. Core `./configure` Recipe

**Keep configurations minimal**: Start with only the flags your target workload actually needs rather than enabling every feature at once. Extra flags add external dependencies, compile/link surface area, and longer stub names—and because TAU supports coexisting configurations in the same `-prefix`, you can add specialized stubs later without disturbing a working baseline.

From the TAU source root directory, combine only the flags needed:

```sh
./configure \
  -prefix=/path/to/install \
  -bfd=download -unwind=download \
  -mpi -openmp -ompt
make -j install
```

### Key Feature Flags

| Feature | Configure Flag(s) | Notes |
|---|---|---|
| Install destination | `-prefix=<dir>` | Installs into `<dir>/<arch>/{bin,lib}` (defaults to in-tree `<arch>/`) |
| Disambiguate similar builds | `-tag=<name>` | Appends custom tag to stub and library names |
| Symbols & stack unwinding | `-bfd=<dir\|download>` `-unwind=<dir\|download>` | Essential for `-ebs` sampling symbol resolution and unwinding; use `-zlib=download` if system zlib is missing |
| MPI | `-mpi` (or `-mpiinc=<dir> -mpilib=<dir>`) | Auto-detects MPI in `PATH`; add `-mpit` for MPI_T counters |
| OpenMP | `-openmp -ompt` | Preferred modern OpenMP path; add `-ompt=download` if the compiler lacks OMPT headers, or `-opari` for source-level OPARI2 |
| Pthreads | `-pthread` | Thread-safe profiling for POSIX-threaded apps |
| POSIX I/O & syscalls | `-iowrapper` / `-syscall` | Enables `tau_exec -io` and `tau_exec -syscall` |
| Hardware counters | `-papi=<dir>` / `-likwid=<dir>` | Enables `TAU_METRICS` with PAPI or LIKWID counters |
| Source instrumentation | `-pdt=<dir>` | Required for PDT source/loop instrumentation (compiler-based `-optCompInst` and SALT do not require PDT) |
| LLVM pass plugin | `-llvm_src=<dir> -llvm_cxx=<cxx>` | Builds TAU's LLVM compiler instrumentation plugin |
| Python | `-python3` or `-python=<interp>` | Requires shared `libpython`; override with `-pythoninc`/`-pythonlib`/`-pythonlibrary` if needed |
| Direct Perfetto tracing | `-perfetto` | Builds bundled Perfetto SDK (requires a C++17 compiler) |
| Direct OTF2 tracing | `-otf=<dir>` or `-otf=download` | Enables `TAU_TRACE_FORMAT=otf2` for Vampir |
| Compiler & MPI suites | `-cc=` `-c++=` `-fortran=` | See [references/compilers-and-mpi.md](references/compilers-and-mpi.md) |
| GPU backends | `-cuda=` `-rocm` `-rocprofsdk` `-level_zero` | See [references/gpu.md](references/gpu.md) |

Run `./configure -help` (or `-fullhelp`) for the complete flag list.

## 3. Coexisting Multi-Configuration Builds

Each `./configure ... && make -j install` adds a new stub (`<prefix>/<arch>/lib/Makefile.tau<options>`) and matching `shared<options>` / `static<options>` libraries **without removing prior configurations**.

A common pattern is installing both a **serial** and an **MPI** configuration into the same prefix:

```sh
# 1. Serial configuration (enables tau_exec -T serial ... and serial Makefile.tau*):
./configure -prefix=/opt/tau -bfd=download -unwind=download -openmp -ompt -iowrapper -perfetto
make -j install

# 2. MPI configuration (adds MPI stub and libraries alongside serial):
./configure -prefix=/opt/tau -bfd=download -unwind=download -mpi -openmp -ompt -iowrapper -perfetto
make -j install
```

- `.last_config` records the most recent `./configure` arguments; `.all_configs` and `.active_stubs` record all configurations built from the source tree.
- Re-use downloaded dependencies on subsequent configures in the same source tree (e.g., `-bfd=download` reuses the already-downloaded build when present).

## 4. Verify the Installation

```sh
export PATH=/path/to/install/<arch>/bin:$PATH
ls /path/to/install/<arch>/lib/Makefile.tau*
tau_exec -help | grep -- '-T '
tau_exec -s -T serial -ebs /bin/true          # Dry-run library check
```

For comprehensive validation of installed stubs against TAU's example suite (from the TAU source root):

```sh
./tau_validate --html --timeout 180 <arch>
```

## 5. Common Pitfalls

- **Offline / air-gapped systems**: `=download` flags (`-bfd=download`, `-unwind=download`, `-otf=download`, `-ompt=download`) fetch tarballs over the network. On offline compute nodes, run `configure` on a login node or point to pre-installed system/Spack paths instead.
- **`PATH` ordering**: `configure` resolves default compilers, MPI wrappers, and `python3` from `PATH`. Load the exact target environment modules *before* running `./configure`.
- **Custom compiler flags**: Pass extra flags with `-useropt='<flags>'` (defaults to `-O2`; e.g., `-useropt='-O2 -g'`).
- **Architecture auto-detection (`-arch=`)**: Omit `-arch=` by default and let `configure` detect the platform. Only pass `-arch=<arch>` as an explicit override when auto-detection selects the wrong target (for example, when TAU detects `craycnl` on a Cray system where you actually want `x86_64`, or vice versa).
- **Switching incompatible compiler suites**: When building with a second compiler suite into the same prefix, pass `-tag=<suite>` (e.g., `-tag=icx` or `-tag=nvhpc`) so stubs and shared libraries do not collide.
