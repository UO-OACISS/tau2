#include <stdio.h>

static volatile double sink = 0.0;

static void compute(int n) {
  double acc = 0.0;
  for (int i = 1; i <= n; ++i) {
    acc += 1.0 / (double)i;
  }
  sink = acc;
}

int main(void) {
  compute(5000000);
  printf("tau_exec result=%.6f\n", sink);
  return 0;
}
