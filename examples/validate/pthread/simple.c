#include <TAU.h>
#include <pthread.h>
#include <stdio.h>

static void *worker(void *arg) {
  int id = *(int *)arg;
  TAU_REGISTER_THREAD();
  TAU_PROFILE_TIMER(wt, "worker()", "void *(void *)", TAU_USER);
  TAU_PROFILE_START(wt);
  long sum = 0;
  for (int i = 1; i <= 10000; ++i) {
    sum += i + id;
  }
  printf("Thread %d sum=%ld\n", id, sum);
  TAU_PROFILE_STOP(wt);
  return NULL;
}

int main(int argc, char **argv) {
  pthread_t t1, t2;
  int id1 = 1, id2 = 2;

  TAU_PROFILE_TIMER(mt, "main()", "int (int, char **)", TAU_DEFAULT);
  TAU_PROFILE_INIT(argc, argv);
  TAU_PROFILE_SET_NODE(0);
  TAU_PROFILE_START(mt);

  pthread_create(&t1, NULL, worker, &id1);
  pthread_create(&t2, NULL, worker, &id2);
  pthread_join(t1, NULL);
  pthread_join(t2, NULL);

  TAU_PROFILE_STOP(mt);
  return 0;
}
