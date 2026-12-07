"""Последовательный метод прогонки для трехдиагональной СЛАУ"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np


def thomas_basic(a, b, c, d):
    """Базовая прогонка. a[0]=0, c[-1]=0; входные массивы не изменяются."""
    a, b, c, d = (np.asarray(v, dtype=np.float64) for v in (a, b, c, d))
    n = b.size
    if n == 0 or any(v.ndim != 1 or v.size != n for v in (a, c, d)):
        raise ValueError("a, b, c, d должны быть непустыми одномерными массивами одинаковой длины")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and
            np.all(np.isfinite(c)) and np.all(np.isfinite(d))):
        raise ValueError("Входные данные содержат NaN или Inf")
    cp = np.zeros(n, dtype=np.float64)
    dp = np.zeros(n, dtype=np.float64)
    pivot = b[0]
    if abs(pivot) <= np.finfo(float).tiny:
        raise np.linalg.LinAlgError("Нулевой ведущий элемент в методе прогонки")
    cp[0] = c[0] / pivot
    dp[0] = d[0] / pivot
    for i in range(1, n):
        pivot = b[i] - a[i] * cp[i - 1]
        if abs(pivot) <= np.finfo(float).tiny:
            raise np.linalg.LinAlgError(f"Нулевой ведущий элемент на шаге {i}")
        cp[i] = c[i] / pivot if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / pivot
    x = np.empty(n, dtype=np.float64)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def thomas_optimized(a, b, c, d):
    """Оптимизированная прогонка: обратные ведущие элементы вычисляются один раз."""
    a, b, c, d = (np.asarray(v, dtype=np.float64) for v in (a, b, c, d))
    n = b.size
    if n == 0 or any(v.ndim != 1 or v.size != n for v in (a, c, d)):
        raise ValueError("a, b, c, d должны быть непустыми одномерными массивами одинаковой длины")
    cp = np.zeros(n, dtype=np.float64)
    dp = np.empty(n, dtype=np.float64)
    pivot = b[0]
    if abs(pivot) <= np.finfo(float).tiny:
        raise np.linalg.LinAlgError("Нулевой ведущий элемент в методе прогонки")
    inv = 1.0 / pivot
    cp[0] = c[0] * inv
    dp[0] = d[0] * inv
    for i in range(1, n):
        pivot = b[i] - a[i] * cp[i - 1]
        if abs(pivot) <= np.finfo(float).tiny:
            raise np.linalg.LinAlgError(f"Нулевой ведущий элемент на шаге {i}")
        inv = 1.0 / pivot
        cp[i] = c[i] * inv if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) * inv
    x = dp.copy()
    for i in range(n - 2, -1, -1):
        x[i] -= cp[i] * x[i + 1]
    return x


def dense_from_tridiagonal(a, b, c):
    n = len(b)
    A = np.diag(b.copy())
    if n > 1:
        A += np.diag(c[:-1], 1) + np.diag(a[1:], -1)
    return A


def residual_norm(a, b, c, x, d):
    r = b * x - d
    if len(x) > 1:
        r[1:] += a[1:] * x[:-1]
        r[:-1] += c[:-1] * x[1:]
    return float(np.linalg.norm(r))


def main():
    ap = argparse.ArgumentParser(description="Проверка последовательного метода прогонки")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    from utils import generate_system
    a, b, c, d, x_exact = generate_system(args.n, args.seed)
    t0 = time.perf_counter(); x = thomas_optimized(a, b, c, d); elapsed = time.perf_counter() - t0
    err = float(np.linalg.norm(x - x_exact, ord=np.inf))
    res = residual_norm(a, b, c, x, d)
    if args.n <= 1000:
        ref = np.linalg.solve(dense_from_tridiagonal(a, b, c), d)
        ref_err = float(np.linalg.norm(x - ref, ord=np.inf))
    else:
        ref_err = float("nan")
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    np.savetxt(out / "x_sequential.dat", x, fmt="%.16e")
    print(f"N={args.n} SEQ_SECONDS={elapsed:.9e} RESIDUAL={res:.9e} EXACT_ERROR={err:.9e} NUMPY_ERROR={ref_err:.9e}")

if __name__ == "__main__":
    main()
