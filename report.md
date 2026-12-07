# Отчет по лабораторной работе №7
# Параллельный метод прогонки для решения СЛАУ с трехдиагональной матрицей

## Сведения о студенте
**Дата:** [2004-10-28]
**Семестр:** 9
**Группа:** ПИН-м-о-26-1
**Дисциплина:** Параллельные вычисления
**Студент:** Горчаков Роман Владимирович

## Сведения о процессоре
**Название:** 11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz (2.50 GHz)
**Количество ядер и потоков:** 4 ядра и 8 потоков
**ОЗУ:** 16.0 Гигабайт

## Цель работы
Освоить технику распараллеливания алгоритмов для работы с разреженными матрицами специального вида.
Реализовать параллельную версию метода прогонки для решения систем линейных уравнений с трехдиагональными матрицами.
Исследовать эффективность параллельного алгоритма по сравнению с последовательной реализацией.

## Теоретическая часть
- **Разреженные матрицы:** Матрицы, в которых большинство элементов нули, а ненулевые элементы расположены определенным, заранее известным образом.
- **Трехдиагональные матрицы:** Матрицы, в которых ненулевые элементы расположены на главной диагонали и двух побочных кодиагоналях
- **Последовательный метод прогонки:** Упрощённый вариант метода Гаусса, который эффективно использует структуру исходной матрицы, содержащую много нулей
- **Параллельный метод прогонки:** Модификация классического метода прогонки. Его суть в распределении вычислений между несколькими вычислительными потоками или процессорами, тем самым ускоряя решение больших задач. 
- **Эффективность распараллеливания:** Показатель того, насколько хорошо параллельный алгоритм использует доступные вычислительные ресурсы (процессоры, ядра, ускорители)

## Практическая часть

### Задача 1: Реализация последовательного метода прогонки
**Цель:** Реализовать последовательный метод прогонки для трехдиагональной системы уравнений, затем оптимизированную версию алгоритма, с уменьшенным количеством операций.

**Код:**
sequential.py

```python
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
```

**Проверка:**
```bash
python src/sequential.py --n 100
python src/sequential.py --n 1000
python src/sequential.py --n 10000
```

**Результаты:**
N=100 SEQ_SECONDS=4.289999997e-04 RESIDUAL=1.377721809e-15 EXACT_ERROR=2.220446049e-16 NUMPY_ERROR=2.220446049e-16
N=1000 SEQ_SECONDS=3.010200000e-03 RESIDUAL=4.910395384e-15 EXACT_ERROR=3.330669074e-16 NUMPY_ERROR=2.220446049e-16
N=10000 SEQ_SECONDS=2.738630000e-02 RESIDUAL=1.558558516e-14 EXACT_ERROR=4.440892099e-16 NUMPY_ERROR=nan
Результат работы программы сохранён в results/x_sequential.dat

### Задача 2: Параллельная реализация метода прогонки
**Цель:** Реализовать функцию распределения трехдиагональной матрицы по процессам, обеспечив равномерное распределение блоков матрицы между процессами и учтя особенности хранения диагональных элементов на границах блоков. Реализовать параллельный прямой и обратный ходы метода Гаусса для локальных блоков.

**Код:**
parallel.py

```python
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
```

benchmark.py

```python
"""Серия замеров MPI-прогонки, CSV и графики по размерам системы."""
import argparse, csv, re, statistics, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "src" / "sequential.py"
PAR = ROOT / "src" / "parallel.py"


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"Команда завершилась с кодом {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[100, 1000, 10000, 50000])
    ap.add_argument("--processes", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--mpiexec", default="mpiexec")
    args = ap.parse_args()
    if args.repeats < 1 or any(n < 2 for n in args.sizes): ap.error("Некорректные размеры или число повторов")
    if any(n < 2*p for n in args.sizes for p in args.processes):
        ap.error("Для блочной схемы требуется N >= 2*число процессов")
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    rows = []
    for n in args.sizes:
        seq_samples = []
        for _ in range(args.repeats):
            txt = run([sys.executable, str(SEQ), "--n", str(n)], ROOT)
            seq_samples.append(float(re.search(r"SEQ_SECONDS=([0-9.eE+-]+)", txt).group(1)))
        t_seq = statistics.mean(seq_samples)
        rows.append(dict(N=n, processes=1, seq_seconds=t_seq, parallel_seconds=t_seq,
                         speedup=1.0, efficiency=1.0, residual="baseline"))
        for p in args.processes:
            samples=[]; residual=""
            for rep in range(args.repeats):
                cmd=[args.mpiexec, "-n", str(p), sys.executable, str(PAR), "--n", str(n)]
                txt=run(cmd, ROOT)
                m=re.search(r"MPI_SECONDS=([0-9.eE+-]+).*?RESIDUAL=([0-9.eE+-]+)", txt)
                if not m: raise RuntimeError(f"Не найден результат MPI в выводе:\n{txt}")
                samples.append(float(m.group(1))); residual=m.group(2)
            tp=statistics.mean(samples)
            rows.append(dict(N=n, processes=p, seq_seconds=t_seq, parallel_seconds=tp,
                             speedup=t_seq/tp, efficiency=t_seq/tp/p, residual=residual))
            print(f"N={n} P={p}: Tseq={t_seq:.6e}s Tmpi={tp:.6e}s S={t_seq/tp:.3f} E={t_seq/tp/p:.3f}")
    csv_path=out/"timings.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for field,ylabel,filename in [("parallel_seconds","Время выполнения, с","execution_time.png"),
                                  ("speedup","Ускорение","speedup.png"),
                                  ("efficiency","Эффективность","efficiency.png")]:
        plt.figure(figsize=(8,5))
        for p in sorted(set(r["processes"] for r in rows)):
            subset=sorted((r for r in rows if r["processes"]==p),key=lambda z:z["N"])
            plt.plot([r["N"] for r in subset],[r[field] for r in subset],marker="o",label=f"P={p}")
        plt.xlabel("Размер системы N"); plt.ylabel(ylabel); plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout()
        plt.savefig(out/filename,dpi=160); plt.close()
    print(f"Таблица и графики сохранены в {out}")

if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
python src/benchmark.py --sizes 100 1000 10000 20000 --processes 2 4 8 --repeats 5 --mpiexec "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe"
```

**Результаты:**
N=100 P=2: Tseq=4.628000e-04s Tmpi=1.261060e-03s S=0.367 E=0.183
N=100 P=4: Tseq=4.628000e-04s Tmpi=1.399400e-03s S=0.331 E=0.083
N=100 P=8: Tseq=4.628000e-04s Tmpi=1.118162e-02s S=0.041 E=0.005
N=1000 P=2: Tseq=4.010460e-03s Tmpi=5.792960e-03s S=0.692 E=0.346
N=1000 P=4: Tseq=4.010460e-03s Tmpi=4.675680e-03s S=0.858 E=0.214
N=1000 P=8: Tseq=4.010460e-03s Tmpi=1.951660e-02s S=0.205 E=0.026
N=10000 P=2: Tseq=3.670778e-02s Tmpi=4.155974e-02s S=0.883 E=0.442
N=10000 P=4: Tseq=3.670778e-02s Tmpi=3.512310e-02s S=1.045 E=0.261
N=10000 P=8: Tseq=3.670778e-02s Tmpi=3.755900e-02s S=0.977 E=0.122
N=20000 P=2: Tseq=6.875538e-02s Tmpi=8.802672e-02s S=0.781 E=0.391
N=20000 P=4: Tseq=6.875538e-02s Tmpi=5.800380e-02s S=1.185 E=0.296
N=20000 P=8: Tseq=6.875538e-02s Tmpi=8.779402e-02s S=0.783 E=0.098
Результаты работы программы сохранены в results/x_parallel.dat

### Сравнительная таблица

| N | Процессы P | Последовательное время, мс | Параллельное время, мс | Ускорение | Эффективность |
|---:|---:|---:|---:|---:|---:|
| 100 | 2 | 0.4628 | 1.26106 | 0.367 | 0.183 |
| 100 | 4 | 0.4628 | 1.3994 | 0.331 | 0.083 |
| 100 | 8 | 0.4628 | 11.18162 | 0.041 | 0.005 |
| 1000 | 2 | 4.010406 | 5.79296 | 0.692 | 0.346 |
| 1000 | 4 | 4.010406 | 4.67568 | 0.858 | 0.214 |
| 1000 | 8 | 4.010406 | 19.5166 | 0.205 | 0.026 |
| 10000 | 2 | 36.70778 | 41.55974 | 0.883 | 0.442 |
| 10000 | 4 | 36.70778 | 35.1231 | 1.045 | 0.261 |
| 10000 | 8 | 36.70778 | 37.559 | 0.977 | 0.122 |
| 20000 | 2 | 68.75538 | 88.02672 | 0.781 | 0.391 |
| 20000 | 4 | 68.75538 | 58.0038 | 1.185 | 0.296 |
| 20000 | 8 | 68.75538 | 87.79402 | 0.783 | 0.098 |

## Выводы

В ходе выполнения лабораторной работы № 7 была освоена техника распараллеливания алгоритмов для работы с разреженными матрицами специального вида, а также реализованы последовательная и параллельная версии метода прогонки для решения систем линейных уравнений с трехдиагональными матрицами.
Параллельный метод прогонки эффективен только на очень больших системах уравнений (оптимальное число процессов - 4). На малых задачах параллельный алгоритм работает значительно медленнее последовательного. Накладные расходы на создание процессов, синхронизацию и пересылку данных между узлами многократно превышают время самих вычислений.


### **Контрольные вопросы:**

1. В чем заключаются основные особенности трехдиагональных матриц?
Ненулевые элементы расположены только на главной, первой нижней и первой верхней диагоналях. 

2. Почему классический метод прогонки нельзя непосредственно распараллелить?
Классический метод прогонки нельзя напрямую распараллелить из-за жёсткой последовательной структуры его вычислений, которая создаёт критический путь - цепочку зависимостей данных, где каждый шаг вычисления зависит от предыдущего.

3. Опишите основные этапы параллельного алгоритма прогонки.
1) Исходная система уравнений разбивается на подсистемы (блоки), которые распределяются между процессорами.
2) Каждый процессор независимо вычисляет локальные прогоночные коэффициенты для своей части системы. В случае встречной прогонки вычисления начинаются одновременно с левой и правой границ области и «встречаются» в некоторой внутренней точке. При блочном подходе каждый процессор обрабатывает свою полосу уравнений и исключает поддиагональные элементы.
3) После каждого шага прямого хода процессорам необходимо обмениваться информацией о граничных значениях коэффициентов с соседними процессорами.
4) На основе обмененных данных формируется новая система уравнений, которая содержит только неизвестные на границах блоков (так называемая редуцированная блочно-трёхдиагональная система).
5) После решения редуцированной системы становятся известны значения неизвестных на границах блоков. Это позволяет начать обратный ход.
6) Каждый процессор независимо вычисляет свои неизвестные, используя уже известные граничные значения и полученные на предыдущем шаге коэффициенты. 
7) Перед вычислением внутренних неизвестных на каждом процессоре может потребоваться дополнительный обмен данными с соседями для обеспечения корректности.
8) Все процессоры одновременно вычисляют искомые неизвестные, используя ранее найденные граничные значения и коэффициенты. 

4. Как организован обмен данными между процессами в параллельной реализации?
Каждый процесс передает правому соседу коэффициент верхней диагонали на правой границе и получает такой коэффициент от левого соседа с помощью `Sendrecv`. Затем локальные коэффициенты Шура собираются на процессе 0. После решения редуцированной системы ее вектор рассылается всем процессам, а локальные части полного решения собираются через `Gatherv`.

5. Какова роль редуцированной системы в параллельном алгоритме?
Роль редуцированной системы в параллельном алгоритме - свести решение исходной сложной задачи к решению нескольких более простых подзадач, которые можно обрабатывать параллельно. Это позволяет эффективно использовать вычислительные ресурсы и значительно ускорить вычисления.

6. Какие функции MPI наиболее эффективны для организации обменов в данном алгоритме?
Для распределения частей диагоналей подходит `Scatterv`, для соседнего обмена — `Sendrecv`, для сбора локальных редуцированных данных — `gather` или `Gatherv`, для распространения редуцированного решения — `bcast`, для сбора полного вектора — `Gatherv`. Выбор определяется структурой данных: коллективные операции удобны для групповых передач, а `Sendrecv` — для регулярного обмена с соседями.

7. Как размер системы влияет на эффективность параллельной реализации?
При малом N время вычислений невелико и преобладают затраты на запуск процессов, синхронизацию и обмены. При увеличении N объем локальной работы растет как N/P, а размер редуцированной системы остается равным 2P. Поэтому эффективность обычно улучшается до тех пор, пока коммуникации, последовательная часть и ограничения аппаратных ресурсов не начинают доминировать.

8. В чем преимущества использования `Sendrecv` по сравнению с раздельными `Send` и `Recv`?
`Sendrecv` объединяет отправку и прием в одной операции и позволяет процессам обмениваться данными одновременно. Это упрощает симметричный обмен между соседями и снижает риск взаимной блокировки, которая может возникнуть, если все процессы сначала выполняют блокирующий `Send`, ожидая соответствующего `Recv`.

9. Как оценивается предельное ускорение параллельного алгоритма прогонки?
Используется закон Амдала: S(P) <= 1/((f  + (1 − f))/P), где f — доля последовательной части. Для данной схемы дополнительное ограничение связано с последовательным решением системы Шура размера 2P и затратами коммуникаций. Поэтому фактическое ускорение не обязано достигать P и может быть меньше единицы на малых системах.

10. В каких практических задачах возникает необходимость решения трехдиагональных систем?
Такие системы возникают при конечно-разностной аппроксимации одномерных краевых задач, решении уравнения теплопроводности и диффузии, неявных схемах для уравнений в частных производных, сплайн-интерполяции, одномерных задачах механики и некоторых задачах квантовой физики. В частности, неявная разностная схема для одномерного уравнения теплопроводности на каждом временном шаге часто приводит к трехдиагональной СЛАУ.