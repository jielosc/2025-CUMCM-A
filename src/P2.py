 

import math
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from typing import Tuple, List, Optional
import os
import sys
import time
import functions as fx

g = fx.g_default
R = fx.R_default
vm = fx.vm_default

M0 = np.array([20000.0, 0.0, 2000.0])
O  = fx.ORIGIN
F0 = np.array([17800.0, 0.0, 1800.0])

t_hit = np.linalg.norm(O - M0) / vm
T_HORIZON = t_hit + 5.0

target_points = fx.TARGET_POINTS_8
K_REQUIRED = 8


THETA_MIN, THETA_MAX = -math.pi, math.pi
V_MIN, V_MAX         = 70.0, 140.0
DROP_MIN, DROP_MAX   = 0.0, t_hit
FUSE_MIN, FUSE_MAX   = 0.0, 8.0

DT_SCAN = 0.1
BISECT_EPS = 1e-5

def coverage_time(theta: float, v: float, t_drop: float, t_fuse: float,
                  dt: float = DT_SCAN) -> float:
    return fx.total_coverage_time(M0, vm, F0, theta, v, t_drop, t_fuse,
                                  dt=dt, eps=BISECT_EPS, k_required=K_REQUIRED,
                                  points=target_points)

class PSO:
    def __init__(self,
                 n_particles: int = 40,
                 iters: int = 200,
                 w_start: float = 0.9,
                 w_end: float = 0.4,
                 c1: float = 1.8,
                 c2: float = 1.8,
                 seed: int = 42,
                 parallel: bool = False,
                 max_workers: Optional[int] = None,
                 backend: str = "process",
                 show_progress: bool = True,
                 log_every: int = 1):
        self.np = n_particles
        self.iters = iters
        self.w_start = w_start
        self.w_end = w_end
        self.c1 = c1
        self.c2 = c2
        self.rng = np.random.default_rng(seed)
        self.parallel = parallel
        self.max_workers = max_workers
        self.backend = backend
        self.show_progress = show_progress
        self.log_every = max(1, int(log_every))

        self.vmax = np.array([
            0.30 * (THETA_MAX - THETA_MIN),
            0.30 * (V_MAX - V_MIN),
            0.30 * (DROP_MAX - DROP_MIN),
            0.30 * (FUSE_MAX - FUSE_MIN),
        ], dtype=float)

    def _clip_and_wrap(self, x: np.ndarray) -> np.ndarray:
        x[0] = fx.wrap_pi(x[0])
        x[1] = min(max(x[1], V_MIN), V_MAX)
        x[2] = min(max(x[2], DROP_MIN), DROP_MAX)
        x[3] = min(max(x[3], FUSE_MIN), FUSE_MAX)
        return x

    def _angle_diff(self, a: float, b: float) -> float:
        return fx.wrap_pi(a - b)

    def _minus(self, xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
        d = xa.copy()
        d[0] = self._angle_diff(xa[0], xb[0])
        d[1:] = xa[1:] - xb[1:]
        return d

    def _add(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        y = x + v
        return self._clip_and_wrap(y)

    def _init_particles(self) -> Tuple[np.ndarray, np.ndarray]:
        X = np.empty((self.np, 4), dtype=float)
        V = np.zeros((self.np, 4), dtype=float)

        vec_xy = np.array([0.0, 200.0, F0[2]]) - F0
        theta_guess = math.atan2(vec_xy[1], vec_xy[0])

        for i in range(self.np):
            if i < max(3, self.np // 10):
                X[i, 0] = fx.wrap_pi(theta_guess + self.rng.normal(0, 0.2))
                X[i, 1] = self.rng.uniform(110.0, 140.0)
                X[i, 2] = self.rng.uniform(0.5, min(8.0, DROP_MAX))
                X[i, 3] = self.rng.uniform(2.0, 5.0)
            else:
                X[i, 0] = self.rng.uniform(THETA_MIN, THETA_MAX)
                X[i, 1] = self.rng.uniform(V_MIN, V_MAX)
                X[i, 2] = self.rng.uniform(DROP_MIN, DROP_MAX)
                X[i, 3] = self.rng.uniform(FUSE_MIN, FUSE_MAX)
            X[i] = self._clip_and_wrap(X[i])
        return X, V

    def maximize(self, fitness_fn) -> Tuple[np.ndarray, float]:
        X, V = self._init_particles()

        P = X.copy()

        def _eval_batch(Xbatch: np.ndarray) -> np.ndarray:
            if not self.parallel:
                return np.array([fitness_fn(x) for x in Xbatch], dtype=float)
            Executor = ProcessPoolExecutor if self.backend == "process" else ThreadPoolExecutor
            with Executor(max_workers=self.max_workers) as ex:
                return np.fromiter(ex.map(fitness_fn, list(Xbatch)), dtype=float, count=Xbatch.shape[0])

        P_fit = _eval_batch(X)

        g_idx = int(np.argmax(P_fit))
        G = P[g_idx].copy()
        G_fit = float(P_fit[g_idx])

        start_time = time.time()
        n_workers = self.max_workers or (os.cpu_count() or 1)
        if self.show_progress:
            par_str = f"parallel={self.parallel}, backend={self.backend}, workers={n_workers}"
            print(f"[PSO] 开始：粒子数={self.np}，迭代={self.iters}，{par_str}")

        def _fmt_time(sec: float) -> str:
            sec = max(0.0, sec)
            m = int(sec // 60)
            s = int(sec % 60)
            return f"{m:02d}:{s:02d}"

        def _progress(it_idx: int, best: float, avg: float):
            if not self.show_progress:
                return
            if (it_idx % self.log_every) != 0 and it_idx != self.iters - 1:
                return
            elapsed = time.time() - start_time
            done = it_idx + 1
            pct = done / self.iters
            eta = (elapsed / done) * (self.iters - done) if done > 0 else 0.0
            bar_len = 30
            filled = int(bar_len * pct)
            bar = "#" * filled + "-" * (bar_len - filled)
            line = (
                f"\r[PSO] |{bar}| {pct*100:6.2f}%  "
                f"最优={best:8.4f}  平均={avg:8.4f}  "
                f"已用={_fmt_time(elapsed)}  估时={_fmt_time(eta)}"
            )
            sys.stdout.write(line)
            sys.stdout.flush()

        for it in range(self.iters):
            w = self.w_start + (self.w_end - self.w_start) * (it / max(1, self.iters - 1))
            r1 = self.rng.random((self.np, 1))
            r2 = self.rng.random((self.np, 1))

            diff_PX = np.vstack([self._minus(P[i], X[i]) for i in range(self.np)])
            diff_GX = np.vstack([self._minus(G,     X[i]) for i in range(self.np)])

            V = w * V + self.c1 * r1 * diff_PX + self.c2 * r2 * diff_GX

            V = np.clip(V, -self.vmax, self.vmax)

            for i in range(self.np):
                X[i] = self._add(X[i], V[i])

            F = _eval_batch(X)
            improved = F > P_fit
            P[improved] = X[improved]
            P_fit[improved] = F[improved]
            g_idx = int(np.argmax(P_fit))
            if P_fit[g_idx] > G_fit:
                G = P[g_idx].copy()
                G_fit = float(P_fit[g_idx])

            _progress(it, G_fit, float(np.mean(F)))

        if self.show_progress:
            sys.stdout.write("\n")
            sys.stdout.flush()

        return G, G_fit

def fitness_from_x(x: np.ndarray) -> float:
    
    theta, v, t_drop, t_fuse = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    if (v < V_MIN) or (v > V_MAX) or (t_drop < DROP_MIN) or (t_drop > DROP_MAX) or (t_fuse < FUSE_MIN) or (t_fuse > FUSE_MAX):
        return -1e6
    return coverage_time(theta, v, t_drop, t_fuse, dt=DT_SCAN)

def compute_strategy_outputs(theta: float, v: float, t_drop: float, t_fuse: float) -> dict:
    info = fx.compute_drop_and_boom(F0, theta, v, t_drop, t_fuse)
    return {
        "theta": theta,
        "v": v,
        "t_drop": t_drop,
        "t_fuse": t_fuse,
        **info,
    }

if __name__ == "__main__":
    def evaluate_and_print(theta_deg: float, v: float, t_drop: float, t_fuse: float) -> None:
        theta = math.radians(theta_deg)
        t_cov = coverage_time(theta, v, t_drop, t_fuse, dt=DT_SCAN)
        info = compute_strategy_outputs(theta, v, t_drop, t_fuse)
        print("\n[评估] 输入：")
        print(f"  航向(度): {theta_deg:.4f}")
        print(f"  速度(m/s): {v:.4f}")
        print(f"  投放延时(s): {t_drop:.4f}")
        print(f"  引信延时(s): {t_fuse:.4f}")
        print("\n[评估] 结果：")
        print(f"  有效遮蔽总时长(s): {t_cov:.6f}")
        print(f"  起爆时刻 t_boom(s): {info['t_boom']:.6f}")
        print(f"  投放点 (x,y,z): {info['uav_drop_point']}")
        print(f"  起爆点 (x,y,z): {info['boom_point']}")

    args = sys.argv[1:]

    if len(args) >= 1 and args[0].lower() == "eval":
        if len(args) != 5:
            print("用法：python P2.py eval <theta_deg> <v> <t_drop> <t_fuse>")
            sys.exit(1)
        try:
            theta_deg = float(args[1])
            v = float(args[2])
            t_drop = float(args[3])
            t_fuse = float(args[4])
        except ValueError:
            print("错误：参数需为数值。例如：python P2.py eval 7.52 82.75 0.10 0.90")
            sys.exit(1)
        evaluate_and_print(theta_deg, v, t_drop, t_fuse)
        sys.exit(0)

    pso = PSO(
        n_particles=80,
        iters=200,
        w_start=0.9,
        w_end=0.5,
        c1=1.8,
        c2=1.6,
        seed=230324,
        parallel=True,
        max_workers=None,
        backend="process",
        show_progress=True,
        log_every=1
    )

    best_x, best_fit = pso.maximize(fitness_from_x)
    theta, v, t_drop, t_fuse = best_x.tolist()

    info = compute_strategy_outputs(theta, v, t_drop, t_fuse)
    print("最优解 (theta[rad], v[m/s], t_drop[s], t_fuse[s]):")
    print(f"  {theta:.6f}, {v:.6f}, {t_drop:.6f}, {t_fuse:.6f}")
    print(f"有效遮蔽总时长(s): {best_fit:.6f}")
    print(f"起爆时刻 t_boom(s): {info['t_boom']:.6f}")
    print(f"投放点 (x,y,z): {info['uav_drop_point']}")
    print(f"起爆点 (x,y,z): {info['boom_point']}")
