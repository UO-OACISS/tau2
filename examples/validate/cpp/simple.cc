#include <TAU.h>
#include <iostream>

static int work(int n) {
  TAU_PROFILE("int work(int)", " ", TAU_USER);
  int sum = 0;
  for (int i = 1; i <= n; ++i) {
    sum += i;
  }
  return sum;
}

int main(int argc, char **argv) {
  TAU_PROFILE("main()", "int (int, char **)", TAU_DEFAULT);
  TAU_PROFILE_INIT(argc, argv);
  TAU_PROFILE_SET_NODE(0);

  int result = work(100);
  std::cout << "Hello, world: " << result << std::endl;
  return 0;
}
