def inner(n):
    total = 0
    for i in range(1, n + 1):
        total += i
    return total


def outer():
    return inner(10000)


if __name__ == "__main__":
    print("Python test total=%d" % outer())
