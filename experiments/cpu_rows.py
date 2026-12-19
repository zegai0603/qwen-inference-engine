"""Why are 2 conversations on CPU slower in total than 1?

batched_decode on CPU: a step costs 18 ms for 1 conversation and 47 ms for 2,
then hardly grows up to 32. This times the multiply behind it, x @ W.T, for a
weight the size of the output layer and 1 to 32 rows of x, next to doing the
same rows one at a time.

python -m experiments.cpu_rows
"""
import time

import torch

W = torch.randn(151936, 896)  # same shape as the output layer


def ms(f, n=30):
    f()  # warm-up
    times = []
    for _ in range(n):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return sorted(times)[n // 2] * 1000  # median


print("rows | x @ W.T, ms | one row at a time, ms")
for rows in (1, 2, 4, 8, 32):
    x = torch.randn(rows, 896)
    together = ms(lambda: x @ W.T)
    one_by_one = ms(lambda: torch.stack([W @ row for row in x]))
    print(f"{rows:4d} | {together:11.2f} | {one_by_one:21.2f}")
