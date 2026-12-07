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
