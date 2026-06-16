 
from __future__ import annotations
import math
import time
import random
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import List, Tuple, Sequence

import numpy as np
import pandas as pd

import functions as fx
from functions import (
    total_coverage_time_multi,
    coverage_intervals_multi,
    compute_drop_and_boom,
    total_coverage_time,
)

PARTICLES    = 80
ITERS        = 150
INERTIA_W    = 0.85
C1           = 1.6
C2           = 1.2
SEED         = 53865483

PARALLEL      = True
WORKERS       = 10
BACKEND       = "process"
SHOW_PROGRESS = True
LOG_EVERY     = 1

TMAX       = 60
FUSE_MAX   = 30.0
K_REQUIRED = 8
DT         = 0.1
EPS        = 1e-5
import os
_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
OUTFILE    = os.path.join(_RESULTS_DIR, "result1.xlsx")

EVAL_SPECIFIED_PLAN = False
EVAL_THETA_DEG      = 4.55
EVAL_V              = 140.0
EVAL_T_DROPS        = [0, 1.0, 11.0]
EVAL_T_FUSES        = [0, 0, 3.6]
EVAL_WRITE_EXCEL    = False

# ---------------------------- 并行评估 worker ---------------------------------
def _p3_eval_worker(args) -> float:
    (x, M0, vm, F0, tmax, fuse_max, k_required, dt, eps) = args
    # 复用本文件的映射逻辑
    theta, v, t_drops, t_fuses = vector_to_strategy(np.asarray(x, dtype=float), tmax, fuse_max)
    return float(total_coverage_time_multi(M0, vm, F0, theta, v, t_drops, t_fuses,
                                           dt=dt, eps=eps, k_required=k_required))

M0_DEFAULT = np.array([20000.0, 0.0, 2000.0], dtype=float)
F0_DEFAULT = np.array([17800.0, 0.0, 1800.0], dtype=float)

VM_DEFAULT = fx.vm_default
SPEED_MIN, SPEED_MAX = 70.0, 140.0
THETA_MIN, THETA_MAX = -math.pi, math.pi

@dataclass
class PSOConfig:
    particles: int = 36
    iters: int = 60
    w: float = 0.72
    c1: float = 1.49
    c2: float = 1.49
    seed: int | None = None
    parallel: bool = True
    workers: int | None = None
    backend: str = "process"
    show_progress: bool = True
    log_every: int = 1

@dataclass
class SearchConfig:
    tmax: float = 80.0
    fuse_max: float = 30.0
    k_required: int = 8
    dt: float = 0.02
    eps: float = 1e-5
    outfile: str = OUTFILE

def _clip(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)

def vector_to_strategy(
    x: np.ndarray,
    tmax: float,
    fuse_max: float,
) -> Tuple[float, float, List[float], List[float]]:
    theta = fx.wrap_pi(float(x[0]))
    v = _clip(float(x[1]), SPEED_MIN, SPEED_MAX)

    b = [float(x[2]), float(x[3]), float(x[4])]
    b = [_clip(bi, 0.0, max(0.0, tmax - 2.0)) for bi in b]
    b.sort()
    t_drop1, t_drop2, t_drop3 = b[0], b[1] + 1.0, b[2] + 2.0
    t_drop1 = _clip(t_drop1, 0.0, tmax)
    t_drop2 = _clip(t_drop2, 0.0, tmax)
    t_drop3 = _clip(t_drop3, 0.0, tmax)
    t_drops = [t_drop1, t_drop2, t_drop3]

    t_fuses = [
        _clip(float(x[5]), 0.0, fuse_max),
        _clip(float(x[6]), 0.0, fuse_max),
        _clip(float(x[7]), 0.0, fuse_max),
    ]
    return theta, v, t_drops, t_fuses

def make_objective(M0, F0, vm: float, scfg: SearchConfig):
    def objective(x: np.ndarray) -> float:
        theta, v, t_drops, t_fuses = vector_to_strategy(x, scfg.tmax, scfg.fuse_max)
        total = total_coverage_time_multi(
            M0, vm, F0, theta, v,
            t_drops, t_fuses,
            dt=scfg.dt, eps=scfg.eps, k_required=scfg.k_required
        )
        return float(total)
    return objective

def pso_optimize(
    objective,
    bounds: List[Tuple[float, float]],
    cfg: PSOConfig,
    worker_static: Tuple[np.ndarray, float, np.ndarray, float, float, int, float, float] | None = None,
) -> Tuple[np.ndarray, float]:
    
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    D = len(bounds)
    N = cfg.particles

    X = np.array([
        [random.uniform(bounds[d][0], bounds[d][1]) for d in range(D)]
        for _ in range(N)
    ], dtype=float)
    V = np.zeros_like(X)

    def clip_to_bounds(vec):
        for d in range(D):
            lo, hi = bounds[d]
            if vec[d] < lo:
                vec[d] = lo
            elif vec[d] > hi:
                vec[d] = hi
        return vec

    def eval_batch(Xbatch: np.ndarray) -> np.ndarray:
        if not cfg.parallel:
            return np.array([objective(Xbatch[i]) for i in range(Xbatch.shape[0])], dtype=float)
        Executor = ProcessPoolExecutor if cfg.backend == "process" else ThreadPoolExecutor
        M0, vm, F0, tmax, fuse_max, k_required, dt, eps = worker_static  # type: ignore
        args_list = [
            (Xbatch[i].tolist(), M0, vm, F0, tmax, fuse_max, k_required, dt, eps)
            for i in range(Xbatch.shape[0])
        ]
        with Executor(max_workers=cfg.workers) as ex:
            return np.fromiter(ex.map(_p3_eval_worker, args_list), dtype=float, count=Xbatch.shape[0])

    scores = eval_batch(X)
    P = X.copy()            # 个体最优位置
    P_scores = scores.copy()

    g_idx = int(np.argmax(scores))
    G = X[g_idx].copy()     # 全局最优位置
    G_score = float(scores[g_idx])

    start_time = time.time()
    def _fmt_time(sec: float) -> str:
        m, s = divmod(int(max(0, sec)), 60)
        return f"{m:02d}:{s:02d}"
    def _progress(it_idx: int, best: float, avg: float):
        if not cfg.show_progress:
            return
        if (it_idx % max(1, cfg.log_every)) != 0 and it_idx != cfg.iters:
            return
        elapsed = time.time() - start_time
        pct = it_idx / cfg.iters
        eta = (elapsed / max(1e-9, it_idx)) * (cfg.iters - it_idx) if it_idx > 0 else 0.0
        bar_len = 30
        filled = int(bar_len * pct)
        bar = "#" * filled + "-" * (bar_len - filled)
        print(f"\r[PSO] |{bar}| {pct*100:6.2f}%  最优={best:8.4f}  平均={avg:8.4f}  已用={_fmt_time(elapsed)}  估时={_fmt_time(eta)}",
              end="", flush=True)

    for it in range(1, cfg.iters + 1):
        r1 = np.random.rand(N, D)
        r2 = np.random.rand(N, D)
        V = cfg.w * V + cfg.c1 * r1 * (P - X) + cfg.c2 * r2 * (G - X)
        X = X + V

        for i in range(N):
            X[i] = clip_to_bounds(X[i])

        scores = eval_batch(X)

        better = scores > P_scores
        P[better] = X[better]
        P_scores[better] = scores[better]

        idx = int(np.argmax(scores))
        if scores[idx] > G_score:
            G = X[idx].copy()
            G_score = float(scores[idx])

        _progress(it, G_score, float(np.mean(scores)))

    if cfg.show_progress:
        print()

    return G, G_score

def save_plan_to_excel(
    outfile: str,
    theta: float,
    v: float,
    t_drops: Sequence[float],
    t_fuses: Sequence[float],
    total_time: float,
):
    theta_deg = math.degrees(theta)
    heading_deg = theta_deg % 360.0

    rows = []
    for idx in range(3):
        info = compute_drop_and_boom(F0_DEFAULT, theta, v, t_drops[idx], t_fuses[idx])
        drop = info["uav_drop_point"]
        boom = info["boom_point"]
        single_time = total_coverage_time(
            M0_DEFAULT, VM_DEFAULT, F0_DEFAULT, theta, v,
            t_drops[idx], t_fuses[idx], dt=DT, eps=EPS, k_required=K_REQUIRED
        )
        rows.append({
            "无人机运动方向": heading_deg,
            "无人机运动速度 (m/s)": v,
            "烟幕干扰弹编号": idx + 1,
            "烟幕干扰弹投放点的x坐标 (m)": float(drop[0]),
            "烟幕干扰弹投放点的y坐标 (m)": float(drop[1]),
            "烟幕干扰弹投放点的z坐标 (m)": float(drop[2]),
            "烟幕干扰弹起爆点的x坐标 (m)": float(boom[0]),
            "烟幕干扰弹起爆点的y坐标 (m)": float(boom[1]),
            "烟幕干扰弹起爆点的z坐标 (m)": float(boom[2]),
            # 该行填写对应“单枚干扰弹”的有效时长
            "有效干扰时长 (s)": float(single_time),
        })

    df = pd.DataFrame(rows)
    note = {
        "无人机运动方向": "注：以x轴为正向，逆时针方向为正，取值0~360（度）。"
    }
    df_note = pd.DataFrame([note])

    with pd.ExcelWriter(outfile, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Sheet1")
        df_note.to_excel(writer, index=False, sheet_name="说明")
    print(f"[OK] 已写出结果到 {outfile}")


def evaluate_specified_plan():
    theta_rad = math.radians(EVAL_THETA_DEG)
    t_drops = list(EVAL_T_DROPS)
    t_fuses = list(EVAL_T_FUSES)
    assert len(t_drops) == 3 and len(t_fuses) == 3, "需要提供3个投放时刻与3个引信延时"

    intervals = coverage_intervals_multi(
        M0_DEFAULT, VM_DEFAULT, F0_DEFAULT, theta_rad, EVAL_V, t_drops, t_fuses,
        dt=DT, eps=EPS, k_required=K_REQUIRED
    )
    total_time_union = float(sum(max(0.0, b - a) for a, b in intervals))

    single_times = [
        float(total_coverage_time(M0_DEFAULT, VM_DEFAULT, F0_DEFAULT, theta_rad, EVAL_V,
                                   t_drops[i], t_fuses[i], dt=DT, eps=EPS, k_required=K_REQUIRED))
        for i in range(3)
    ]

    print("\n[评估指定方案]")
    print(f"  航向(度): {EVAL_THETA_DEG:.4f}")
    print(f"  速度(m/s): {EVAL_V:.4f}")
    for i in range(3):
        print(f"  干扰弹{i+1}: t_drop={t_drops[i]:.3f}s, t_fuse={t_fuses[i]:.3f}s, 单弹时长={single_times[i]:.6f}s")
    print(f"  并集总时长(s): {total_time_union:.6f}")
    print(f"  区间列表: {intervals}")

    if EVAL_WRITE_EXCEL:
        save_plan_to_excel(OUTFILE, theta_rad, EVAL_V, t_drops, t_fuses, total_time_union)

def main():
    if EVAL_SPECIFIED_PLAN:
        evaluate_specified_plan()
        return

    pso_cfg = PSOConfig(
        particles=PARTICLES,
        iters=ITERS,
        w=INERTIA_W,
        c1=C1,
        c2=C2,
        seed=SEED,
        parallel=PARALLEL,
        workers=WORKERS,
        backend=BACKEND,
        show_progress=SHOW_PROGRESS,
        log_every=LOG_EVERY,
    )
    s_cfg = SearchConfig(
        tmax=TMAX,
        fuse_max=FUSE_MAX,
        k_required=K_REQUIRED,
        dt=DT,
        eps=EPS,
        outfile=OUTFILE,
    )

    print("=== P3: PSO 搜索开始 ===")
    print(f"PSO：粒子数={pso_cfg.particles}，迭代={pso_cfg.iters}，种子={pso_cfg.seed}")
    print(f"搜索：tmax={s_cfg.tmax}，fuse_max={s_cfg.fuse_max}，k={s_cfg.k_required}，dt={s_cfg.dt}，eps={s_cfg.eps}")

    bounds = [
        (THETA_MIN, THETA_MAX),
        (SPEED_MIN, SPEED_MAX),
        (0.0, max(0.0, s_cfg.tmax - 2.0)),
        (0.0, max(0.0, s_cfg.tmax - 2.0)),
        (0.0, max(0.0, s_cfg.tmax - 2.0)),
        (0.0, s_cfg.fuse_max),
        (0.0, s_cfg.fuse_max),
        (0.0, s_cfg.fuse_max),
    ]

    objective = make_objective(M0_DEFAULT, F0_DEFAULT, VM_DEFAULT, s_cfg)
    worker_static = (M0_DEFAULT, VM_DEFAULT, F0_DEFAULT, s_cfg.tmax, s_cfg.fuse_max,
                     s_cfg.k_required, s_cfg.dt, s_cfg.eps)
    gbest_pos, gbest_score = pso_optimize(objective, bounds, pso_cfg, worker_static)

    theta, v, t_drops, t_fuses = vector_to_strategy(gbest_pos, s_cfg.tmax, s_cfg.fuse_max)
    intervals = coverage_intervals_multi(
        M0_DEFAULT, VM_DEFAULT, F0_DEFAULT, theta, v, t_drops, t_fuses,
        dt=s_cfg.dt, eps=s_cfg.eps, k_required=s_cfg.k_required
    )
    total_time = float(sum(max(0.0, b - a) for a, b in intervals))

    print("\n=== 最优解 ===")
    print(f"theta={theta:.6f} rad ({math.degrees(theta):.3f} deg), v={v:.3f} m/s")
    for j in range(3):
        print(f"  canister {j+1}: t_drop={t_drops[j]:.3f}s, t_fuse={t_fuses[j]:.3f}s, t_boom={t_drops[j]+t_fuses[j]:.3f}s")
    print(f"并集遮蔽总时长={total_time:.6f}s")

    save_plan_to_excel(
        s_cfg.outfile, theta, v, t_drops, t_fuses, total_time
    )

if __name__ == "__main__":
    main()
