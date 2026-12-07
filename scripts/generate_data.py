#!/usr/bin/env python3
"""
Генерация тестовых данных для ЛР №7
"""
import numpy as np
import os

def generate_tridiagonal_data(N, seed, output_dir):
    """Генерация данных трехдиагональной матрицы"""
    if N < 2:
        raise ValueError("N должно быть >= 2")
        
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    # 1. Генерация векторов диагоналей и правой части (длиной N)
    # Используем случайные числа, b (главная диагональ) сделаем чуть больше 
    # для обеспечения диагонального преобладания (чтобы система имела решение)
    a = np.random.rand(N)
    b = np.random.rand(N) + 2.0 
    c = np.random.rand(N)
    d = np.random.rand(N)

    # Корректируем крайние элементы диагоналей, которые не входят в матрицу
    a[0] = 0.0
    c[N-1] = 0.0

    # 2. Сохранение векторов в отдельные файлы a, b, c, d
    np.savetxt(os.path.join(output_dir, "a.dat"), a)
    np.savetxt(os.path.join(output_dir, "b.dat"), b)
    np.savetxt(os.path.join(output_dir, "c.dat"), c)
    np.savetxt(os.path.join(output_dir, "d.dat"), d)

    # 3. Создание полной квадратной матрицы AData.dat
    # np.diag(b) - главная
    # np.diag(a[1:], -1) - нижняя
    # np.diag(c[:-1], 1) - верхняя
    A = np.diag(b) + np.diag(a[1:], k=-1) + np.diag(c[:-1], k=1)
    
    np.savetxt(os.path.join(output_dir, "AData.dat"), A)
    np.savetxt(os.path.join(output_dir, "bData.dat"), d)

    # 4. Файл параметров (N теперь только одно, так как матрица квадратная)
    with open(os.path.join(output_dir, "in.dat"), "w") as f:
        f.write(f"{N}\n")

    print(f"Данные успешно сгенерированы в папке '{output_dir}'")
    print(f"Размерность матрицы: {N}x{N}")

if __name__ == "__main__":
    # Указываем N (количество строк/столбцов)
    generate_tridiagonal_data(N=15000, seed=42, output_dir="data")