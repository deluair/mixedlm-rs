"""Independent NumPy REML through orthogonal ANOVA projections."""

import time

import numpy as np

day, y = np.loadtxt("panel.csv", skiprows=1, delimiter=",", unpack=True)
groups, sizes = np.unique(day, return_counts=True)
assert np.all(sizes == sizes[0]) and np.all(np.diff(day) >= 0)
matrix = np.ascontiguousarray(y).reshape(len(groups), -1)
t = time.perf_counter_ns()
g, m = matrix.shape
means = matrix.mean(axis=1)
grand = means.mean()
within = matrix.var(axis=1, ddof=1).mean()
between = means.var(ddof=1) * m
if between <= within:
    between = within = matrix.var(ddof=1)
tau = (between - within) / m
ll = -0.5 * (
    (y.size - 1) * (1 + np.log(2 * np.pi))
    + (g - 1) * np.log(between)
    + (y.size - g) * np.log(within)
    + np.log(y.size)
)
elapsed = (time.perf_counter_ns() - t) / 1e6
print(elapsed, grand, tau, within, ll / y.size)
