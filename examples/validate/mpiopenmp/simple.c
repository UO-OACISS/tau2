#include <TAU.h>
#include <mpi.h>
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char **argv) {
  int rank = 0;
  int size = 1;
  int provided = 0;
  long local_sum = 0;
  long global_sum = 0;

  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  TAU_PROFILE_TIMER(mt, "main()", "int (int, char **)", TAU_DEFAULT);
  TAU_PROFILE_START(mt);

#pragma omp parallel reduction(+:local_sum)
  {
    TAU_PROFILE_TIMER(pt, "mpi_openmp_region", " ", TAU_USER);
    TAU_PROFILE_START(pt);
    int i;
#pragma omp for
    for (i = 1; i <= 10000; ++i) {
      local_sum += i + rank;
    }
    TAU_PROFILE_STOP(pt);
  }

  MPI_Allreduce(&local_sum, &global_sum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) {
    printf("MPI+OpenMP ranks=%d global_sum=%ld\n", size, global_sum);
  }

  TAU_PROFILE_STOP(mt);
  MPI_Finalize();
  return 0;
}
