"""Генерация и чтение тестовых трехдиагональных систем."""
from pathlib import Path
import numpy as np


def split_counts(n, size):
    q, r = divmod(int(n), int(size))
    counts = np.full(size, q, dtype=np.int32)
    counts[:r] += 1
    displs = np.zeros(size, dtype=np.int32)
    if size > 1:
        displs[1:] = np.cumsum(counts[:-1])
    return counts, displs


def generate_system(n, seed=42):
    """Строго диагонально преобладающая система с заранее известным решением."""
    if n < 2:
        raise ValueError("Размер системы N должен быть не меньше 2")
    rng = np.random.default_rng(seed)
    a = np.zeros(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    a[1:] = rng.uniform(-0.5, 0.5, n - 1)
    c[:-1] = rng.uniform(-0.5, 0.5, n - 1)
    b = np.abs(a) + np.abs(c) + 2.0
    x_exact = rng.uniform(-1.0, 1.0, n)
    d = b * x_exact
    d[1:] += a[1:] * x_exact[:-1]
    d[:-1] += c[:-1] * x_exact[1:]
    return a, b, c, d, x_exact


def load_vectors(data_dir):
    """Читает a.dat,b.dat,c.dat,d.dat либо плотную AData.dat/bData.dat.

    Для совместимости с предыдущими работами AData.dat принимается только если
    это квадратная трехдиагональная матрица. Файлы пользователя не перезаписываются.
    """
    root = Path(data_dir)
    compact = [root / f"{name}.dat" for name in ("a", "b", "c", "d")]
    if all(p.exists() for p in compact):
        a, b, c, d = [np.loadtxt(p, dtype=np.float64).reshape(-1) for p in compact]
        return validate_vectors(a, b, c, d)

    matrix_path, rhs_path = root / "AData.dat", root / "bData.dat"
    if matrix_path.exists() and rhs_path.exists():
        A = np.loadtxt(matrix_path, dtype=np.float64)
        if A.ndim == 1:
            dims_path = root / "in.dat"
            if not dims_path.exists():
                raise ValueError("AData.dat содержит плоский массив; для восстановления матрицы нужен in.dat с N и M")
            dims = np.loadtxt(dims_path, dtype=np.int64).reshape(-1)
            if dims.size < 2:
                raise ValueError("in.dat должен содержать N и M")
            n_in, m_in = int(dims[0]), int(dims[1])
            if n_in != m_in or A.size != n_in * m_in:
                raise ValueError("Плоский AData.dat можно использовать только для квадратной матрицы N×N")
            A = A.reshape(m_in, n_in)
        if A.shape[0] != A.shape[1]:
            raise ValueError(f"AData.dat имеет размер {A.shape}; трехдиагональная СЛАУ должна быть квадратной")
        n = A.shape[0]
        mask = np.ones_like(A, dtype=bool)
        idx = np.arange(n)
        mask[idx, idx] = False
        if n > 1:
            mask[idx[1:], idx[:-1]] = False
            mask[idx[:-1], idx[1:]] = False
        if np.any(np.abs(A[mask]) > 1e-12):
            raise ValueError("AData.dat не является трехдиагональной матрицей. Используйте отдельные a.dat,b.dat,c.dat,d.dat или генерацию")
        a = np.zeros(n); b = np.diag(A).copy(); c = np.zeros(n)
        if n > 1:
            a[1:] = np.diag(A, -1); c[:-1] = np.diag(A, 1)
        d = np.loadtxt(rhs_path, dtype=np.float64).reshape(-1)
        return validate_vectors(a, b, c, d)
    raise FileNotFoundError("Не найдены a.dat,b.dat,c.dat,d.dat или совместимая пара AData.dat,bData.dat")


def validate_vectors(a, b, c, d):
    a, b, c, d = [np.asarray(v, dtype=np.float64).reshape(-1) for v in (a, b, c, d)]
    n = b.size
    if n < 2 or any(v.size != n for v in (a, c, d)):
        raise ValueError("Диагонали и правая часть должны иметь одинаковую длину N >= 2")
    if not all(np.all(np.isfinite(v)) for v in (a, b, c, d)):
        raise ValueError("Входные данные содержат NaN или Inf")
    a = a.copy(); c = c.copy(); a[0] = 0.0; c[-1] = 0.0
    return tuple(np.ascontiguousarray(v) for v in (a, b, c, d))
