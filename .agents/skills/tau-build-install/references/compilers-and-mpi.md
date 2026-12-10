# Compiler Suites, MPI, and OpenMP Build Reference

Reference for `tau-build-install` when configuring TAU for specific compiler toolchains, MPI implementations, and OpenMP runtimes.

## 1. Compiler Suite Selection

Specify compilers with `-cc=<c>`, `-c++=<cxx>`, and `-fortran=<fc>` (names in `PATH` or full paths). Always keep C, C++, and Fortran from the same toolchain and ABI family where possible.

| Toolchain | Recommended Flags | Notes |
|---|---|---|
| **GNU** | `-cc=gcc -c++=g++ -fortran=gfortran` | Default on most Linux systems. |
| **LLVM / Clang** | `-cc=clang -c++=clang++ -fortran=flang` (or `gfortran`) | Supports `-finstrument-functions-after-inlining`; mixed `clang` + `gfortran` is supported. |
| **Intel oneAPI** | `-cc=icx -c++=icpx -fortran=ifx` | Prefer `ifx` over classic `ifort` (removed in oneAPI 2024+). |
| **AMD ROCm / AOCC** | `-cc=amdclang -c++=amdclang++ -fortran=amdflang` | Use alongside `-rocm -rocprofsdk` on AMD GPU systems (or `hipcc` where required). |
| **NVIDIA HPC SDK** | `-cc=nvc -c++=nvcpp -fortran=nvfortran` (or `pgcc`/`pgc++`/`pgi`) | Pair with `-openacc` / `-cuda=<dir>` when profiling OpenACC/CUDA codes. |
| **HPE Cray (`PrgEnv-*`)** | `-cc=cc -c++=CC -fortran=ftn` | Load the target `PrgEnv-{gnu,cray,intel,nvidia,amd}` module first; let `configure` auto-detect architecture (pass `-arch=craycnl` or `-arch=x86_64` only if auto-detection picks the wrong target). Use `-tag=<prgenv>` when installing multiple PrgEnvs into one prefix. |

### Compiler Build Notes
- **Compiler flag overrides**: `-useropt='<flags>'` replaces the default `-O2`. For C++17 features such as `-perfetto`, ensure the chosen C++ compiler supports C++17.
- **Building `libunwind` with non-GCC compilers**: If `-unwind=download` fails to compile under a vendor compiler, add `-unwind_gcc` to build `libunwind` with `gcc` while keeping the target compiler for TAU. Add `-static_libunwind` if you need static `libunwind.a`.
- **PDT compiler mismatch**: If PDT was built with a different C++ compiler than TAU (e.g., `g++` for PDT, `icpx` for TAU), pass `-pdt_c++=g++`.

## 2. MPI Configuration

### Auto-Detection (Default)
Ensure the target MPI wrappers (`mpicc`, `mpicxx`, `mpif90` / `mpiifx` / Cray `cc`) are first in `PATH`, then pass:

```sh
./configure -mpi ...
```

### Explicit MPI Paths
When MPI wrappers are absent or auto-detection picks the wrong MPI installation, specify paths explicitly:

```sh
./configure \
  -mpiinc=/path/to/mpi/include \
  -mpilib=/path/to/mpi/lib \
  -mpilibrary=-lmpi \
  ...
```

- **MPI_T interface**: Add `-mpit` to enable MPI Tool Information Interface profiling.
- **Fortran `mpi_f08`**: Match the Fortran compiler (`-fortran=...`) to the exact Fortran compiler used to build the MPI library so module/ABI bindings align.
- **Cray MPI**: With Cray wrappers (`cc`/`CC`/`ftn`), `-mpi` uses the Cray wrapper environment directly.

## 3. OpenMP Configuration

| Mode | Flags | When to Use |
|---|---|---|
| **OMPT (recommended)** | `-openmp -ompt` | Standard low-overhead runtime interface for modern LLVM, Intel oneAPI, AMD, and GCC (with LLVM/OMPT runtime) builds; works with `tau_exec -ompt` without recompiling. |
| **OMPT with downloaded runtime** | `-openmp -ompt=download` | Use when the system compiler/OpenMP runtime does not ship `omp-tools.h` / OMPT support. |
| **OPARI2 (source rewriting)** | `-openmp -opari` | Fallback when OMPT is unavailable and compile-time directive instrumentation is acceptable (requires recompiling with TAU compiler wrappers). |

## 4. Example Combined HPC Configure Commands

### Linux + GCC + OpenMPI + OMPT + PAPI + Perfetto
```sh
./configure \
  -prefix=/opt/tau \
  -cc=gcc -c++=g++ -fortran=gfortran \
  -bfd=download -unwind=download \
  -mpi -openmp -ompt=download -iowrapper \
  -papi=/opt/papi -perfetto
make -j install
```

### Cray System (`PrgEnv-gnu`) + MPI + OMPT
```sh
./configure \
  -prefix=/opt/tau -tag=gnu \
  -cc=cc -c++=CC -fortran=ftn \
  -bfd=download -unwind=download \
  -mpi -openmp -ompt
make -j install
```
