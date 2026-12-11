#include <TAU.h>
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char **argv) {
  TAU_PROFILE_TIMER(mt, "main()", "int (int, char **)", TAU_DEFAULT);
  TAU_PROFILE_INIT(argc, argv);
  TAU_PROFILE_SET_NODE(0);
  TAU_PROFILE_START(mt);

  long sum = 0;
  int nthreads = 1;

#pragma omp parallel reduction(+:sum)
  {
    TAU_PROFILE_TIMER(pt, "openmp_region", " ", TAU_USER);
    TAU_PROFILE_START(pt);
#ifdef _OPENMP
#pragma omp single
    nthreads = omp_get_num_threads();
#endif
    int i;
#pragma omp for
    for (i = 1; i <= 10000; ++i) {
      sum += i;
    }
    TAU_PROFILE_STOP(pt);
  }

  printf("OpenMP threads=%d sum=%ld\n", nthreads, sum);
  TAU_PROFILE_STOP(mt);
  return 0;
}
