# GPU Backend Build Reference (CUDA, ROCm, Intel Level Zero / SYCL)

Reference for `tau-build-install` when configuring TAU with GPU and accelerator profiling support. All GPU flags combine with `-mpi`, `-openmp -ompt`, `-bfd=download`, `-unwind=download`, `-iowrapper`, `-perfetto`, and `-tag=<name>`.

## 1. NVIDIA CUDA / CUPTI (and NCCL)

```sh
./configure \
  -prefix=/opt/tau \
  -cuda=/usr/local/cuda \
  -bfd=download -unwind=download \
  -mpi -openmp -ompt -iowrapper
make -j install
```

- `-cuda=<dir>` points to the top-level CUDA toolkit directory (containing `include/` and `extras/CUPTI/`). It enables both CUDA/CUPTI and OpenCL profiling.
- **NCCL**: Add `-nccl_include=<dir> -nccl_library=<dir>` to also intercept NCCL collective communications.
- **OpenACC (NVIDIA HPC SDK)**: Pair `-cuda=<dir>` with `-openacc` (and `-openacclib=<dir>` if needed) when profiling OpenACC codes.
- **Runtime library path**: Ensure `<cuda>/extras/CUPTI/lib64` is in `LD_LIBRARY_PATH` when running `tau_exec -cupti`.
- **Verify build**: Run `tau_cupti_avail` (if built in `<prefix>/<arch>/bin/`) and `tau_exec -s -T serial,cupti -cupti /bin/true`.

## 2. AMD ROCm / HIP

### Modern ROCm (6.2+, Recommended): ROCprofiler-SDK

```sh
./configure \
  -prefix=/opt/tau \
  -rocm=/opt/rocm -rocprofsdk \
  -bfd=download -unwind=download \
  -mpi -openmp -ompt -iowrapper
make -j install
```

- `-rocm[=<dir>]` defaults to `/opt/rocm`.
- `-rocprofsdk[=<dir>]` selects the modern ROCprofiler-SDK backend (recommended for ROCm 6.2+).
- **PC Sampling on ROCm**: Add `-elfutils=<dir>` or `-elfutils=download` (required by TAU for ROCm PC sampling).
- **System/power metrics**: Add `-rocmsmi=<dir>` if `rocm_smi` is outside the default ROCm tree.

### Older ROCm (5.x / Legacy Backends)

Only use these when targeting older ROCm installations without ROCprofiler-SDK:

- ROCprofiler v2: `-rocm=<dir> -rocprofv2`
- Legacy rocprofiler + roctracer: `-rocm=<dir> -rocprofiler=<dir> -roctracer=<dir>` (add `-hip=<dir>` if HIP is in a separate path)

- **Verify build**: Run `tau_rocm_avail` (in `<prefix>/<arch>/bin/`) and `tau_exec -s -T serial,rocm,rocprofsdk -rocm /bin/true`.

## 3. Intel oneAPI / SYCL / Level Zero

Load the Intel oneAPI environment (`setvars.sh` or `module load oneapi`) before configuring:

```sh
./configure \
  -prefix=/opt/tau \
  -cc=icx -c++=icpx -fortran=ifx \
  -level_zero \
  -bfd=download -unwind=download \
  -mpi -openmp -ompt -iowrapper
make -j install
```

- `-level_zero[=<dir>]` enables Intel Level Zero / SYCL GPU profiling (omit `=<dir>` to auto-detect from the active oneAPI environment, or pass the Level Zero root path).
- **Hardware metrics & assembly/PC sampling**: Add `-level_metrics[=<dir>]` (Level Zero Metrics Discovery) and `-intel_iga_lib[=<dir>]` (Intel Graphics Assembler) when available.
- **Profiler backend override**: TAU selects the Level Zero profiler implementation automatically; `-force_new_l0` and `-force_legacy_l0` override auto-selection if needed for a specific driver/SDK generation.
- **Standalone OpenCL**: Pass `-opencl=<dir>` when profiling OpenCL without CUDA or Level Zero.
- **Verify build**: Run `tau_l0_avail` (in `<prefix>/<arch>/bin/`) and `tau_exec -s -T serial,level_zero -l0 /bin/true`.

## 4. Multi-Config Tip for GPU Systems

Build both a **serial GPU** configuration and an **MPI GPU** configuration into the same `-prefix` (using `-tag=` if mixing compiler suites), so both single-node (`tau_exec -T serial,cupti ...`) and multi-node (`mpirun ... tau_exec -T mpi,cupti ...`) runs resolve cleanly.
