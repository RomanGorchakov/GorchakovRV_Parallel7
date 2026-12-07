"""Параллельный метод прогонки для трехдиагональной СЛАУ"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
from mpi4py import MPI
from sequential import thomas_optimized, residual_norm
from utils import generate_system, load_vectors, split_counts


def solve_many_rhs(lower, diag, upper, rhs):
    """Одна факторизация трехдиагональной матрицы для нескольких правых частей."""
    m = len(diag)
    if m == 0:
        return np.empty((0, rhs.shape[1]), dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    cp = np.zeros(m, dtype=np.float64)
    dp = np.empty_like(rhs)
    pivot = diag[0]
    if abs(pivot) <= np.finfo(float).tiny:
        raise np.linalg.LinAlgError("Внутренний блок имеет нулевой ведущий элемент")
    inv = 1.0 / pivot
    if m > 1:
        cp[0] = upper[0] * inv
    dp[0] = rhs[0] * inv
    for i in range(1, m):
        pivot = diag[i] - lower[i] * cp[i - 1]
        if abs(pivot) <= np.finfo(float).tiny:
            raise np.linalg.LinAlgError(f"Нулевой ведущий элемент внутреннего блока на шаге {i}")
        inv = 1.0 / pivot
        if i < m - 1:
            cp[i] = upper[i] * inv
        dp[i] = (rhs[i] - lower[i] * dp[i - 1]) * inv
    for i in range(m - 2, -1, -1):
        dp[i] -= cp[i] * dp[i + 1]
    return dp


def condense_local(a, b, c, d):
    """Исключает внутренние неизвестные блока и возвращает 2x2 систему Шура."""
    m = len(b)
    if m < 2:
        raise ValueError("Каждому процессу требуется не менее двух неизвестных")
    if m == 2:
        return (float(b[0]), float(c[0]), float(a[1]), float(b[1]),
                float(d[0]), float(d[1]), np.empty(0), np.empty(0), np.empty(0))

    # Внутренний индекс j соответствует глобальным индексам 1..m-2.
    lo = np.zeros(m - 2, dtype=np.float64)
    if m > 3:
        lo[1:] = a[2:m-1]
    di, up = b[1:m-1], c[1:m-1]
    rhs = np.zeros((m - 2, 3), dtype=np.float64)
    rhs[0, 0] = a[1]       # T_IE * x_left
    rhs[-1, 1] = c[m - 2] # T_IE * x_right
    rhs[:, 2] = d[1:m-1]
    solved = solve_many_rhs(lo, di, up, rhs)
    q_left, q_right, z = solved[:, 0], solved[:, 1], solved[:, 2]

    s00 = b[0] - c[0] * q_left[0]
    s01 = -c[0] * q_right[0]
    s10 = -a[-1] * q_left[-1]
    s11 = b[-1] - a[-1] * q_right[-1]
    r0 = d[0] - c[0] * z[0]
    r1 = d[-1] - a[-1] * z[-1]
    return (float(s00), float(s01), float(s10), float(s11),
            float(r0), float(r1), q_left, q_right, z)


def distribute_diagonals(comm, root_arrays, n):
    rank, size = comm.Get_rank(), comm.Get_size()
    counts, displs = split_counts(n, size)
    local = [np.empty(int(counts[rank]), dtype=np.float64) for _ in range(4)]
    for k in range(4):
        recv = [local[k], int(counts[rank]), MPI.DOUBLE]
        send = [root_arrays[k], counts, displs, MPI.DOUBLE] if rank == 0 else None
        comm.Scatterv(send, recv, root=0)
    return local, counts, displs


def parallel_solve(comm, root_arrays):
    rank, size = comm.Get_rank(), comm.Get_size()
    n = len(root_arrays[1]) if rank == 0 else None
    n = comm.bcast(n, root=0)
    if n < 2 * size:
        raise ValueError(f"Для {size} процессов нужно N >= {2*size}, получено N={n}")

    local_arrays, counts, displs = distribute_diagonals(comm, root_arrays, n)
    a, b, c, d = local_arrays
    local_data = condense_local(a, b, c, d)
    s00, s01, s10, s11, r0, r1, q_left, q_right, z = local_data

    # Обмен правым верхним коэффициентом с правым соседом; получаем коэффициент
    # предыдущего блока для верхней диагонали редуцированной системы.
    right = rank + 1 if rank + 1 < size else MPI.PROC_NULL
    left = rank - 1 if rank > 0 else MPI.PROC_NULL
    sendbuf = np.array([c[-1]], dtype=np.float64)
    recvbuf = np.zeros(1, dtype=np.float64)
    comm.Sendrecv(sendbuf, dest=right, sendtag=71,
                  recvbuf=recvbuf, source=left, recvtag=71)
    left_upper = float(recvbuf[0]) if rank > 0 else 0.0

    record = (s00, s01, s10, s11, r0, r1,
              float(a[0]), float(c[-1]), left_upper, int(counts[rank]))
    records = comm.gather(record, root=0)

    if rank == 0:
        nr = 2 * size
        ra = np.zeros(nr, dtype=np.float64)
        rb = np.zeros(nr, dtype=np.float64)
        rc = np.zeros(nr, dtype=np.float64)
        rd = np.zeros(nr, dtype=np.float64)
        for p, item in enumerate(records):
            p00, p01, p10, p11, pr0, pr1, a_left, c_right, received_left_c, _ = item
            i = 2 * p
            rb[i], rc[i], rd[i] = p00, p01, pr0
            ra[i + 1], rb[i + 1], rd[i + 1] = p10, p11, pr1
            if p > 0:
                # Верхняя связь приходит через Sendrecv от предыдущего процесса.
                rc[i - 1] = received_left_c
                # Нижняя связь хранится в первом коэффициенте a текущего блока.
                ra[i] = a_left
        reduced = thomas_optimized(ra, rb, rc, rd)
    else:
        reduced = None

    reduced = comm.bcast(reduced, root=0)
    x_left, x_right = float(reduced[2 * rank]), float(reduced[2 * rank + 1])
    m = len(b)
    local_x = np.empty(m, dtype=np.float64)
    local_x[0], local_x[-1] = x_left, x_right
    if m > 2:
        local_x[1:-1] = z - q_left * x_left - q_right * x_right

    if rank == 0:
        x_full = np.empty(n, dtype=np.float64)
        recv_spec = [x_full, counts, displs, MPI.DOUBLE]
    else:
        x_full = None
        recv_spec = None
    comm.Gatherv(local_x, recv_spec, root=0)
    return x_full


def main():
    ap = argparse.ArgumentParser(description="MPI-реализация блочной прогонки")
    ap.add_argument("--n", type=int, default=10000, help="Размер генерируемой системы")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--use-existing", action="store_true", help="Загрузить пользовательские диагонали из data/")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    root_arrays = None
    x_exact = None
    if rank == 0:
        if args.use_existing:
            root_arrays = load_vectors(args.data_dir)
        else:
            *root_arrays, x_exact = generate_system(args.n, args.seed)
    comm.Barrier()
    t0 = MPI.Wtime()
    x = parallel_solve(comm, root_arrays)
    elapsed = MPI.Wtime() - t0
    elapsed = comm.reduce(elapsed, op=MPI.MAX, root=0)
    if rank == 0:
        a, b, c, d = root_arrays
        res = residual_norm(a, b, c, x, d)
        err = float(np.linalg.norm(x - x_exact, ord=np.inf)) if x_exact is not None else float("nan")
        out = Path(__file__).resolve().parents[1] / "results"
        out.mkdir(exist_ok=True)
        np.savetxt(out / "x_parallel.dat", x, fmt="%.16e")
        if not args.quiet:
            print(f"N={len(x)} PROCESSES={size} MPI_SECONDS={elapsed:.9e} RESIDUAL={res:.9e} EXACT_ERROR={err:.9e}")
            print("Result saved in results/x_parallel.dat")

if __name__ == "__main__":
    main()
