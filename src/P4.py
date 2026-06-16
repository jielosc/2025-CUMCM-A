 
"""问题4：三架无人机各投一弹，最大化联合遮蔽时长。"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from itertools import product
from typing import List, Tuple, Dict, Optional

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import functions as fx

 
G = 9.8
MISSILE_SPEED = float(getattr(fx, 'vm_default', 300.0))
CLOUD_R = float(getattr(fx, 'R_default', 10.0))
TARGET_BUFFER = 0.0
R_EFFECTIVE = CLOUD_R + TARGET_BUFFER
CLOUD_LIFETIME = float(getattr(fx, 'cloud_effective_time', 20.0))
CLOUD_SINK = float(getattr(fx, 'cloud_sink_speed', 3.0))

O = np.array([0.0, 0.0, 0.0])
PT = np.array([0.0, 200.0, 5.0])
M1_0 = np.array([20000.0, 0.0, 2000.0])
FY = {
    'FY1': np.array([17800.0,     0.0, 1800.0]),
    'FY2': np.array([12000.0,  1400.0, 1400.0]),
    'FY3': np.array([ 6000.0, -3000.0,  700.0]),
}

TARGET_POINTS = getattr(fx, 'TARGET_POINTS_8', np.array([
    [ +7, 200 + 7,  0], [ -7, 200 + 7,  0],
    [ +7, 200 - 7,  0], [ -7, 200 - 7,  0],
    [ +7, 200 + 7, 10], [ -7, 200 + 7, 10],
    [ +7, 200 - 7, 10], [ -7, 200 - 7, 10],
], dtype=float))
K_REQUIRED = 8

T_MAX = float(np.linalg.norm(M1_0 - O) / MISSILE_SPEED)

DT = 0.1
TE_STEP = 0.25
TE_MIN = 0.0
ALPHAS = [float(x) for x in np.linspace(0.0, 1.0, 41)]
ALIGN_FRACS = [0.0, 0.20, 0.35, 0.50, 0.65]

USE_FINE_ALIGN_GRID = True
ALIGN_FINE_STEP = 1.0
OFFSET_RADII = [50.0, 100.0, 200.0]
OFFSET_ANGLES = 6

USE_MULTI_ANCHORS = False
ALPHA_EXTEND = 0.10
REFINE_USE_LOCAL_GRID = True
REFINE_LOCAL_DXS = [-30.0, 0.0, 30.0]
REFINE_TOP_OFFSETS = 3

 
USE_LOCAL_TE_SAMPLING = True
TE_SAMPLES_PER_SEED = 5
REFINE_MICRO_JITTER = True
REFINE_MICRO_STEP = 15.0

BEAM_WIDTH = 6
OVERLAP_LAMBDA = 0.25
 
def _gen_candidates_for_talign(args) -> List[Candidate]:
    name, f0_arr, t_align, t_grid, m_grid = args
    f0 = np.array(f0_arr)
    z_i = float(f0[2])
    results: List[Candidate] = []

    anchors = [PT]
    if ALPHA_EXTEND > 0:
        alpha_list = [float(x) for x in np.linspace(-ALPHA_EXTEND, 1.0 + ALPHA_EXTEND, len(ALPHAS))]
    else:
        alpha_list = ALPHAS

    m_talign = missile_pos(t_align)
    for P_anchor in anchors:
        AB = P_anchor - m_talign
        for alpha in alpha_list:
            L = m_talign + alpha * AB
            Lx, Ly, Lz = float(L[0]), float(L[1]), float(L[2])

            offsets_ring = [(0.0, 0.0)]
            for r in OFFSET_RADII:
                for k in range(OFFSET_ANGLES):
                    phi = 2.0 * math.pi * k / OFFSET_ANGLES
                    offsets_ring.append((r * math.cos(phi), r * math.sin(phi)))
            if REFINE_USE_LOCAL_GRID:
                offsets_grid = [(dx, dy) for dx in REFINE_LOCAL_DXS for dy in REFINE_LOCAL_DXS]
            else:
                offsets_grid = []

            seen = set()
            offsets = []
            for dx, dy in offsets_ring + offsets_grid:
                key = (round(dx, 6), round(dy, 6))
                if key not in seen:
                    seen.add(key)
                    offsets.append((dx, dy))

            scored = []
            for dx, dy in offsets:
                c_align = np.array([Lx + dx, Ly + dy, Lz], dtype=float)
                s = quick_k_count_at_t(m_talign, c_align)
                scored.append((-s, dx * dx + dy * dy, dx, dy))
            scored.sort()
            top_offsets = scored[:REFINE_TOP_OFFSETS] if REFINE_TOP_OFFSETS > 0 else scored

            if REFINE_MICRO_JITTER and len(top_offsets) > 0:
                best = top_offsets[0]
                _, _, bx, by = best
                micro = [(bx + REFINE_MICRO_STEP, by), (bx - REFINE_MICRO_STEP, by),
                         (bx, by + REFINE_MICRO_STEP), (bx, by - REFINE_MICRO_STEP)]
                for dx, dy in micro:
                    key = (round(dx, 6), round(dy, 6))
                    if key in seen:
                        continue
                    seen.add(key)
                    c_align = np.array([Lx + dx, Ly + dy, Lz], dtype=float)
                    s = quick_k_count_at_t(m_talign, c_align)
                    scored.append((-s, (dx - bx) * (dx - bx) + (dy - by) * (dy - by), dx, dy))
                scored.sort()
                top_offsets = scored[:REFINE_TOP_OFFSETS] if REFINE_TOP_OFFSETS > 0 else scored

            s_val = CLOUD_SINK
            B = z_i - Lz - s_val * t_align
            for _neg_s, _r2, dx, dy in top_offsets:
                pe_xy = np.array([Lx + dx, Ly + dy], dtype=float)
                r_xy = float(np.linalg.norm(pe_xy - f0[:2]))
                te_lo_v = r_xy / SPEED_MAX
                te_hi_v = r_xy / SPEED_MIN
                te_lo_z = -B / s_val if s_val > 0 else 0.0
                te_lo = max(TE_MIN, 0.0, te_lo_v, te_lo_z)
                te_hi = min(T_MAX, te_hi_v)
                if not (te_lo < te_hi) or TE_SAMPLES_PER_SEED <= 0:
                    continue

                te_list = np.linspace(te_lo, te_hi, num=TE_SAMPLES_PER_SEED)
                for te in te_list:
                    z_e = Lz + s_val * (t_align - te)
                    if z_e > z_i:
                        continue
                    dZ = z_i - z_e
                    delta = math.sqrt(max(0.0, 2.0 * dZ / G))
                    tau = te - delta
                    if tau < 0.0 or te <= 1e-9:
                        continue
                    v = r_xy / te
                    if not (SPEED_MIN <= v <= SPEED_MAX):
                        continue

                    pe_cand = np.array([pe_xy[0], pe_xy[1], z_e], dtype=float)
                    dir_xy = pe_cand[:2] - f0[:2]
                    theta = math.degrees(math.atan2(float(dir_xy[1]), float(dir_xy[0])))
                    dir_xy_u = unit(dir_xy)
                    release_xy = f0[:2] + v * tau * dir_xy_u
                    release_point = np.array([release_xy[0], release_xy[1], z_i])

                    mask, dist_eff = evaluate_single_candidate(pe_cand, float(te), t_grid, m_grid)
                    cover_t = float(mask.sum() * DT)
                    if cover_t <= 0.0:
                        continue

                    results.append(Candidate(
                        uav=name, te=float(te), pe=pe_cand, v=float(v), theta_deg=float(theta),
                        delta=float(delta), tau=float(tau), release_point=release_point,
                        coverage_mask=mask, coverage_time=cover_t, dist_pt_time=dist_eff
                    ))

    return results

TOP_K = 25
SPEED_MIN, SPEED_MAX = 70.0, 140.0

USE_PARALLEL = True
MAX_WORKERS = 10

def _print_progress(prefix: str, done: int, total: int, start_ts: float) -> None:
    elapsed = time.time() - start_ts
    rate = (done / elapsed) if elapsed > 0 else 0.0
    pct = 100.0 * done / max(1, total)
    eta = (total - done) / rate if rate > 0 else float('inf')
    print(f"\r{prefix} {done}/{total} ({pct:5.1f}%) | {rate:.1f} it/s | ETA {eta:5.1f}s", end='', flush=True)

ENABLE_COORDINATE_DESCENT = True
CD_ROUNDS = 2
CD_TE_STEPS_ROUND1 = [-1.0, -0.5, 0.5, 1.0]
CD_TE_STEPS_ROUND2 = [-0.4, -0.2, 0.2, 0.4]
CD_DXY_ROUND1 = [-40.0, -20.0, 0.0, 20.0, 40.0]
CD_DXY_ROUND2 = [-15.0, -8.0, 0.0, 8.0, 15.0]
ENABLE_GAP_FILL = True
GAP_MAX_WIDTH = 3.0
GAP_TE_ADJ = [0.8, -0.8, 0.4, -0.4]

def unit(v: np.ndarray) -> np.ndarray:
    return fx.unit(v)


def missile_pos(t: float) -> np.ndarray:
    return fx.missile_pos(M1_0, MISSILE_SPEED, t)


def precompute_missile_grid(t_grid: np.ndarray) -> np.ndarray:
    return fx.missile_pos_grid(M1_0, MISSILE_SPEED, t_grid)


def point_to_segment_distance(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    return fx.segment_point_min_dist(A, B, P)


def cloud_center_at(t: float, pe: np.ndarray, te: float) -> np.ndarray:
    return pe + np.array([0.0, 0.0, -CLOUD_SINK * (t - te)])

def quick_k_count_at_t(m_t: np.ndarray, c_t: np.ndarray) -> int:
    P = TARGET_POINTS.astype(float)
    AB = P - m_t[None, :]
    AB2 = np.sum(AB * AB, axis=1)
    eps = 1e-9
    r = c_t[None, :] - m_t[None, :]
    tparam = np.sum(r * AB, axis=1) / np.maximum(AB2, eps)
    tparam = np.clip(tparam, 0.0, 1.0)
    proj = m_t[None, :] + tparam[:, None] * AB
    dist = np.linalg.norm(c_t[None, :] - proj, axis=1)
    return int(np.sum(dist <= R_EFFECTIVE))


@dataclass
class Candidate:
    uav: str
    te: float
    pe: np.ndarray
    v: float
    theta_deg: float
    delta: float
    tau: float
    release_point: np.ndarray
    coverage_mask: np.ndarray
    coverage_time: float
    dist_pt_time: np.ndarray = field(default=None, repr=False)


def _gen_candidates_for_te(args) -> List[Candidate]:
    name, f0_arr, te, t_grid, m_grid = args
    f0 = np.array(f0_arr)
    z_i = float(f0[2])
    results: List[Candidate] = []

    if USE_FINE_ALIGN_GRID:
        t_align_values = np.arange(te, min(T_MAX, te + CLOUD_LIFETIME) + 1e-9, ALIGN_FINE_STEP)
    else:
        t_align_values = [min(T_MAX, te + frac * CLOUD_LIFETIME) for frac in ALIGN_FRACS]

    anchors = [PT]
    if ALPHA_EXTEND > 0:
        alpha_list = [float(x) for x in np.linspace(-ALPHA_EXTEND, 1.0 + ALPHA_EXTEND, len(ALPHAS))]
    else:
        alpha_list = ALPHAS

    for t_align in t_align_values:
        m_talign = missile_pos(t_align)
        for P_anchor in anchors:
            AB = P_anchor - m_talign
            for alpha in alpha_list:
                L = m_talign + alpha * AB
                base_pe = L + np.array([0.0, 0.0, CLOUD_SINK * (t_align - te)])

                offsets_ring = [(0.0, 0.0)]
                for r in OFFSET_RADII:
                    for k in range(OFFSET_ANGLES):
                        phi = 2.0 * math.pi * k / OFFSET_ANGLES
                        offsets_ring.append((r * math.cos(phi), r * math.sin(phi)))
                if REFINE_USE_LOCAL_GRID:
                    offsets_grid = [(dx, dy) for dx in REFINE_LOCAL_DXS for dy in REFINE_LOCAL_DXS]
                else:
                    offsets_grid = []
                seen = set()
                offsets = []
                for dx, dy in offsets_ring + offsets_grid:
                    key = (round(dx, 6), round(dy, 6))
                    if key not in seen:
                        seen.add(key)
                        offsets.append((dx, dy))

                scored = []
                Lz = float(L[2])
                for dx, dy in offsets:
                    c_align = np.array([base_pe[0] + dx, base_pe[1] + dy, Lz], dtype=float)
                    s = quick_k_count_at_t(m_talign, c_align)
                    scored.append((-s, dx * dx + dy * dy, dx, dy))
                scored.sort()
                top_offsets = scored[:REFINE_TOP_OFFSETS] if REFINE_TOP_OFFSETS > 0 else scored

                for _neg_s, _r2, dx, dy in top_offsets:
                    pe_xy = base_pe[:2] + np.array([dx, dy])
                    pe_cand = np.array([pe_xy[0], pe_xy[1], base_pe[2]])

                    z_e = float(pe_cand[2])
                    if z_e > z_i:
                        continue
                    dZ = z_i - z_e
                    delta = math.sqrt(max(0.0, 2.0 * dZ / G))
                    if delta > te:
                        continue
                    tau = te - delta

                    r_xy = float(np.linalg.norm(pe_cand[:2] - f0[:2]))
                    if te <= 1e-9:
                        continue
                    v = r_xy / te
                    if not (SPEED_MIN <= v <= SPEED_MAX):
                        continue

                    dir_xy = pe_cand[:2] - f0[:2]
                    theta = math.degrees(math.atan2(float(dir_xy[1]), float(dir_xy[0])))

                    dir_xy_u = unit(dir_xy)
                    release_xy = f0[:2] + v * tau * dir_xy_u
                    release_point = np.array([release_xy[0], release_xy[1], z_i])

                    mask, dist_eff = evaluate_single_candidate(pe_cand, te, t_grid, m_grid)
                    cover_t = float(mask.sum() * DT)
                    if cover_t <= 0.0:
                        continue

                    results.append(Candidate(
                        uav=name, te=float(te), pe=pe_cand, v=float(v), theta_deg=float(theta),
                        delta=float(delta), tau=float(tau), release_point=release_point,
                        coverage_mask=mask, coverage_time=cover_t, dist_pt_time=dist_eff
                    ))

    return results


 

from typing import Tuple as _Tuple

def evaluate_single_candidate(pe: np.ndarray, te: float, t_grid: np.ndarray, m_grid: np.ndarray) -> _Tuple[np.ndarray, np.ndarray]:
    """返回(遮蔽布尔序列, 距离矩阵 dist[8,K])，单云按 K-of-8 判定；无效时刻距离设为 ∞ 便于并集最小化。"""
    mask = np.zeros_like(t_grid, dtype=bool)
    alive = (t_grid >= te) & (t_grid <= te + CLOUD_LIFETIME)
    if not np.any(alive):
        return mask, np.full((len(TARGET_POINTS), len(t_grid)), np.inf, dtype=float)

    idx = np.where(alive)[0]
    ts = t_grid[idx]
    M = m_grid[idx, :]
    C = np.column_stack([
        np.full_like(ts, pe[0]),
        np.full_like(ts, pe[1]),
        np.full_like(ts, pe[2] - CLOUD_SINK * (ts - te)),
    ])

    above = C[:, 2] >= 0.0

    P = TARGET_POINTS.astype(float)
    M_b = M[None, :, :]
    C_b = C[None, :, :]
    P_b = P[:, None, :]
    AB = P_b - M_b
    AB2 = np.sum(AB * AB, axis=2)
    eps = 1e-9
    Rv = C_b - M_b
    tparam = np.sum(Rv * AB, axis=2) / np.maximum(AB2, eps)
    tparam = np.clip(tparam, 0.0, 1.0)
    proj = M_b + tparam[..., None] * AB
    dist = np.linalg.norm(C_b - proj, axis=2)

    eff_mask = above
    dist_eff = dist.copy()
    dist_eff[:, ~eff_mask] = np.inf

    covered_pts = (dist <= R_EFFECTIVE) & eff_mask[None, :]
    count = covered_pts.sum(axis=0)
    mask[idx] = (count >= K_REQUIRED)

    full_dist = np.full((len(P), len(t_grid)), np.inf, dtype=float)
    full_dist[:, idx] = dist_eff
    return mask, full_dist

 

def build_candidate_from_te_pe(uav: str, te: float, pe: np.ndarray, t_grid: np.ndarray, m_grid: np.ndarray) -> Optional[Candidate]:
    """给定 UAV、起爆时刻 te 与起爆点 pe，若可达则返回新 Candidate，否则 None。z_e 保持 pe[2] 不变。"""
    f0 = FY[uav]
    z_i = float(f0[2])
    if te <= 1e-9:
        return None
    z_e = float(pe[2])
    if z_e > z_i:
        return None
    dZ = z_i - z_e
    delta = math.sqrt(max(0.0, 2.0 * dZ / G))
    tau = te - delta
    if tau < 0.0:
        return None
    r_xy = float(np.linalg.norm(pe[:2] - f0[:2]))
    v = r_xy / te
    if not (SPEED_MIN <= v <= SPEED_MAX):
        return None
    dir_xy = pe[:2] - f0[:2]
    theta = math.degrees(math.atan2(float(dir_xy[1]), float(dir_xy[0])))
    dir_xy_u = unit(dir_xy)
    release_xy = f0[:2] + v * tau * dir_xy_u
    release_point = np.array([release_xy[0], release_xy[1], z_i])
    mask, dist_eff = evaluate_single_candidate(pe, float(te), t_grid, m_grid)
    cover_t = float(mask.sum() * DT)
    if cover_t <= 0.0:
        return None
    return Candidate(
        uav=uav, te=float(te), pe=pe.astype(float), v=float(v), theta_deg=float(theta),
        delta=float(delta), tau=float(tau), release_point=release_point,
        coverage_mask=mask, coverage_time=cover_t, dist_pt_time=dist_eff
    )


def union_time_and_mask(cands: List[Candidate], t_grid: np.ndarray) -> Tuple[float, np.ndarray]:
    """基于 dist_pt_time 的并集 K-of-8，返回(时长, 掩码)。"""
    if not cands:
        return 0.0, np.zeros_like(t_grid, dtype=bool)
    Dmin = np.minimum.reduce([c.dist_pt_time for c in cands])
    covered_pts = (Dmin <= R_EFFECTIVE)
    count = covered_pts.sum(axis=0)
    union_mask = (count >= K_REQUIRED)
    return float(union_mask.sum() * DT), union_mask


 

def coordinate_descent_refine(cands_in: List[Candidate], t_grid: np.ndarray, m_grid: np.ndarray) -> Tuple[List[Candidate], float, np.ndarray]:
    if not ENABLE_COORDINATE_DESCENT:
        T, U = union_time_and_mask(cands_in, t_grid)
        return cands_in, T, U
    cands = [c for c in cands_in]
    best_T, best_U = union_time_and_mask(cands, t_grid)

    def _round_sets(r: int):
        if r == 0:
            return CD_TE_STEPS_ROUND1, CD_DXY_ROUND1
        return CD_TE_STEPS_ROUND2, CD_DXY_ROUND2

    improved = True
    for r in range(min(CD_ROUNDS, 4)):
        if not improved:
            break
        improved = False
        te_steps, dxy_set = _round_sets(r)
        
        shifts = [(dx, 0.0) for dx in dxy_set if dx != 0.0] + [(0.0, dy) for dy in dxy_set if dy != 0.0] + [(0.0, 0.0)]
        for i in range(len(cands)):
            base = cands[i]
            best_local = base
            best_local_T = best_T
            for dte in te_steps + [0.0]:
                te_new = max(0.0, min(T_MAX, base.te + dte))
                for dx, dy in shifts:
                    if dte == 0.0 and dx == 0.0 and dy == 0.0:
                        continue
                    pe_new = np.array([base.pe[0] + dx, base.pe[1] + dy, base.pe[2]], dtype=float)
                    cand_new = build_candidate_from_te_pe(base.uav, te_new, pe_new, t_grid, m_grid)
                    if cand_new is None:
                        continue
                    tmp = cands.copy()
                    tmp[i] = cand_new
                    T_tmp, U_tmp = union_time_and_mask(tmp, t_grid)
                    if T_tmp > best_local_T + 1e-6:
                        best_local_T = T_tmp
                        best_local = cand_new
                        best_U = U_tmp
            if best_local is not base:
                cands[i] = best_local
                best_T = best_local_T
                improved = True
    return cands, best_T, best_U


 

def fill_gaps_adjust(cands_in: List[Candidate], t_grid: np.ndarray, m_grid: np.ndarray) -> Tuple[List[Candidate], float, np.ndarray]:
    if not ENABLE_GAP_FILL:
        T, U = union_time_and_mask(cands_in, t_grid)
        return cands_in, T, U
    cands = [c for c in cands_in]
    T_best, U_best = union_time_and_mask(cands, t_grid)

    def _intervals(mask: np.ndarray) -> List[Tuple[float, float]]:
        return mask_to_intervals(mask, t_grid)

    iters = 0
    while iters < 6:
        iters += 1
        gaps = []
        ints = _intervals(U_best)
        
        prev = 0.0
        for (a, b) in ints:
            if a - prev > 1e-9:
                gaps.append((prev, a))
            prev = b
        if T_MAX - prev > 1e-9:
            gaps.append((prev, T_MAX))
        
        gaps = [g for g in gaps if (g[1] - g[0]) <= GAP_MAX_WIDTH and (g[1] - g[0]) > 1e-6]
        if not gaps:
            break
        improved = False
        for (g0, g1) in gaps:
            best_gain = 0.0
            best_pair = None
            for i in range(len(cands)):
                base = cands[i]
                for dte in GAP_TE_ADJ:
                    te_new = max(0.0, min(T_MAX, base.te + dte))
                    pe_new = base.pe.copy()
                    cand_new = build_candidate_from_te_pe(base.uav, te_new, pe_new, t_grid, m_grid)
                    if cand_new is None:
                        continue
                    tmp = cands.copy()
                    tmp[i] = cand_new
                    T_tmp, U_tmp = union_time_and_mask(tmp, t_grid)
                    gain = T_tmp - T_best
                    
                    ints_new = mask_to_intervals(U_tmp, t_grid)
                    covers_gap = any((max(a, g0) < min(b, g1)) for (a, b) in ints_new)
                    if covers_gap and gain > best_gain + 1e-6:
                        best_gain = gain
                        best_pair = (i, cand_new, T_tmp, U_tmp)
            if best_pair is not None:
                i, cand_new, T_tmp, U_tmp = best_pair
                cands[i] = cand_new
                T_best, U_best = T_tmp, U_tmp
                improved = True
        if not improved:
            break
    return cands, T_best, U_best


def generate_candidates_for_uav(name: str,
                                 f0: np.ndarray,
                                 t_grid: np.ndarray,
                                 top_k: int = TOP_K) -> List[Candidate]:
    """阶段I：基于 t_e & alpha 生成候选，并评估单弹遮蔽时长，返回 Top-K。"""
    z_i = float(f0[2])
    m_grid = precompute_missile_grid(t_grid)

    if USE_LOCAL_TE_SAMPLING:
        
        t_align_vals = np.arange(0.0, T_MAX + 1e-9, ALIGN_FINE_STEP)
        if USE_PARALLEL:
            start_ts = time.time()
            tasks = [(name, f0, float(tal), t_grid, m_grid) for tal in t_align_vals]
            results_all: List[Candidate] = []
            total = len(tasks)
            print(f"{name} 并行生成候选：{total} 个 t_align 栅格，进程数={MAX_WORKERS or os.cpu_count()} ...")
            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = [ex.submit(_gen_candidates_for_talign, t) for t in tasks]
                done = 0
                for fut in as_completed(futures):
                    part = fut.result()
                    results_all.extend(part)
                    done += 1
                    _print_progress(f"{name} 进度:", done, total, start_ts)
            print()
            results = results_all
        else:
            results: List[Candidate] = []
            start_ts = time.time()
            total = len(t_align_vals)
            for idx, tal in enumerate(t_align_vals, 1):
                results.extend(_gen_candidates_for_talign((name, f0, float(tal), t_grid, m_grid)))
                _print_progress(f"{name} 进度:", idx, total, start_ts)
            print()
    else:
        
        te_vals = np.arange(TE_MIN, T_MAX + 1e-9, TE_STEP)
        if USE_PARALLEL:
            start_ts = time.time()
            tasks = [(name, f0, float(te), t_grid, m_grid) for te in te_vals]
            results_all: List[Candidate] = []
            total = len(tasks)
            print(f"{name} 并行生成候选：{total} 个 te 栅格，进程数={MAX_WORKERS or os.cpu_count()} ...")
            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = [ex.submit(_gen_candidates_for_te, t) for t in tasks]
                done = 0
                for fut in as_completed(futures):
                    part = fut.result()
                    results_all.extend(part)
                    done += 1
                    _print_progress(f"{name} 进度:", done, total, start_ts)
            print()
            results = results_all
        else:
            
            results: List[Candidate] = []
            start_ts = time.time()
            te_vals = np.arange(TE_MIN, T_MAX + 1e-9, TE_STEP)
            for idx, te in enumerate(te_vals, 1):
                results.extend(_gen_candidates_for_te((name, f0, float(te), t_grid, m_grid)))
                _print_progress(f"{name} 进度:", idx, len(te_vals), start_ts)
            print()

    results.sort(key=lambda c: c.coverage_time, reverse=True)
    return results[:top_k]


def choose_best_combo(cands_by_uav: Dict[str, List[Candidate]], t_grid: np.ndarray) -> Tuple[List[Candidate], float, np.ndarray]:
    keys = list(cands_by_uav.keys())
    Klen = len(t_grid)

    def _union_from_Dmin(Dmin: np.ndarray) -> np.ndarray:
        covered_pts = (Dmin <= R_EFFECTIVE)
        count = covered_pts.sum(axis=0)
        return (count >= K_REQUIRED)

    single_masks = {u: [c.coverage_mask for c in cands] for u, cands in cands_by_uav.items()}

    beam = [{
        'selected': [],
        'used_uav': set(),
        'Dmin': np.full((len(TARGET_POINTS), Klen), np.inf, dtype=float),
        'union_mask': np.zeros(Klen, dtype=bool),
        'union_time': 0.0,
        'score': 0.0,
    }]

    for step in range(3):
        new_beam = []
        for node in beam:
            used = node['used_uav']
            for u in keys:
                if u in used:
                    continue
                for idx_c, c in enumerate(cands_by_uav.get(u, [])):
                    Dmin_tmp = np.minimum(node['Dmin'], c.dist_pt_time)
                    union_tmp = _union_from_Dmin(Dmin_tmp)
                    time_tmp = float(union_tmp.sum() * DT)
                    overlap = 0.0
                    for s_u, s_c in zip([x.uav for x in node['selected']], [None]*len(node['selected'])):
                        pass
                    for s in node['selected']:
                        overlap += float(np.logical_and(s.coverage_mask, c.coverage_mask).sum() * DT)
                    score_tmp = time_tmp - OVERLAP_LAMBDA * overlap
                    new_beam.append({
                        'selected': node['selected'] + [c],
                        'used_uav': used | {u},
                        'Dmin': Dmin_tmp,
                        'union_mask': union_tmp,
                        'union_time': time_tmp,
                        'score': score_tmp,
                    })
        if not new_beam:
            break
        new_beam.sort(key=lambda nd: nd['score'], reverse=True)
        beam = new_beam[:BEAM_WIDTH]

    if not beam:
        return [], 0.0, np.zeros(Klen, dtype=bool)
    best_node = max(beam, key=lambda nd: nd['union_time'])
    return best_node['selected'], best_node['union_time'], best_node['union_mask']


from typing import List as _List, Tuple as _Tuple

def _set_zh_font():
    import matplotlib
    fonts = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Arial Unicode MS']
    matplotlib.rcParams['font.sans-serif'] = fonts + matplotlib.rcParams.get('font.sans-serif', [])
    matplotlib.rcParams['axes.unicode_minus'] = False

def mask_to_intervals(mask: np.ndarray, t_grid: np.ndarray) -> _List[_Tuple[float, float]]:
    """复用共享助手：布尔掩码转区间。"""
    return fx.mask_to_intervals(mask, t_grid)


def plot_timeline(best_cands: _List[Candidate], union_mask: np.ndarray, t_grid: np.ndarray, out_png: str = "coverage_timeline.png") -> None:
    import matplotlib.pyplot as plt
    _set_zh_font()
    fig, ax = plt.subplots(figsize=(12, 3.8))
    lanes = ["FY1", "FY2", "FY3", "联合"]
    ymap = {lanes[i]: i for i in range(len(lanes))}
    ax.set_ylim(-0.8, len(lanes) - 0.2)
    ax.set_yticks(list(ymap.values()))
    ax.set_yticklabels(lanes)
    ax.set_xlim(0.0, 30.0)
    ax.set_xlabel("时间（秒）")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    for c in best_cands:
        intervals = mask_to_intervals(c.coverage_mask, t_grid)
        for (t0, t1) in intervals:
            ax.hlines(ymap[c.uav], t0, t1, linewidth=6)
            y_lane = ymap[c.uav]
        ax.vlines(c.tau, ymap[c.uav] - 0.35, ymap[c.uav] + 0.35, linestyles=":", linewidth=1.5)
        ax.vlines(c.te,  ymap[c.uav] - 0.35, ymap[c.uav] + 0.35, linestyles="-.", linewidth=1.5)
        y_lane = ymap[c.uav]
    union_intervals = mask_to_intervals(union_mask, t_grid)
    for (t0, t1) in union_intervals:
        ax.hlines(ymap["联合"], t0, t1, linewidth=8)
        y_union = ymap["联合"]
    ax.set_title("遮蔽时间轴（横条：遮蔽；虚线：投放 τ；点划线：起爆 t_e）")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

def plot_topdown(best_cands: _List[Candidate], t_grid: np.ndarray, out_png: str = "topdown_plan.png") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    _set_zh_font()

    fig, ax = plt.subplots(figsize=(10, 8))

    M_grid = precompute_missile_grid(t_grid)
    M_xy = M_grid[:, :2]
    ax.plot(M_xy[:, 0], M_xy[:, 1], linewidth=2, label="导弹轨迹")
    ax.scatter([M1_0[0]], [M1_0[1]], marker="s", s=60)
    ax.scatter([O[0]], [O[1]], marker="*", s=100)

    tgt_center = (0.0, 200.0)
    R_T = float(np.mean(np.abs(TARGET_POINTS[:, 0]))) if TARGET_POINTS.size else 7.0
    tgt_patch = Circle(tgt_center, R_T, fill=False, linestyle=":", linewidth=1.5)
    ax.add_patch(tgt_patch)

    for c in best_cands:
        f0 = FY[c.uav]
        f0_xy = f0[:2]
        rel_xy = c.release_point[:2]
        pe_xy = c.pe[:2]

        ax.plot([f0_xy[0], rel_xy[0]], [f0_xy[1], rel_xy[1]], linewidth=2, label=f"{c.uav} 航迹")
        ax.plot([rel_xy[0], pe_xy[0]], [rel_xy[1], pe_xy[1]], linestyle="--", linewidth=1.5)

        ax.scatter([f0_xy[0]], [f0_xy[1]], marker="^", s=70)
        ax.scatter([rel_xy[0]], [rel_xy[1]], marker="o", s=50)
        ax.scatter([pe_xy[0]], [pe_xy[1]], marker="x", s=70)
        cloud_patch = Circle((pe_xy[0], pe_xy[1]), R_EFFECTIVE, fill=False, linestyle="-.", linewidth=1.0)
        ax.add_patch(cloud_patch)

    from matplotlib.lines import Line2D
    leg1 = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=True)
    ax.add_artist(leg1)
    marker_handles = [
        Line2D([0], [0], marker='^', linestyle='None', label='起点', markersize=8),
        Line2D([0], [0], marker='o', linestyle='None', label='投放（τ）', markersize=8),
        Line2D([0], [0], marker='x', linestyle='None', label='起爆（t_e）', markersize=8),
    ]
    ax.legend(handles=marker_handles, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x（米）")
    ax.set_ylabel("y（米）")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_title("无人机投弹策略俯视图")
    plt.subplots_adjust(bottom=0.28)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


 

def solve_p4() -> None:
    print("T_MAX ≈ %.3f s" % T_MAX)
    t_grid = np.arange(0.0, T_MAX + 1e-9, DT)
    m_grid_all = precompute_missile_grid(t_grid)

    
    cands_by = {}
    for name, f0 in FY.items():
        cands = generate_candidates_for_uav(name, f0, t_grid, top_k=TOP_K)
        if len(cands) == 0:
            print(f"[警告] {name} 无可行候选，请考虑放宽 ALPHAS 或增大 TE_MAX/减小 TE_MIN/步长。")
        else:
            print(f"{name} 候选数: {len(cands)}, 单弹最佳遮蔽: {max(c.coverage_time for c in cands):.2f} s")
        cands_by[name] = cands

    
    for name in list(FY.keys()):
        if len(cands_by[name]) == 0:
            
            zero_mask = np.zeros_like(t_grid, dtype=bool)
            cands_by[name] = [Candidate(
                uav=name, te=0.0, pe=FY[name], v=SPEED_MIN, theta_deg=0.0,
                delta=0.0, tau=0.0, release_point=FY[name],
                coverage_mask=zero_mask, coverage_time=0.0
            )]

    
    best_cands, total_cov, union_mask = choose_best_combo(cands_by, t_grid)
    print("联合遮蔽时长(粗粒度): %.2f s" % total_cov)

    
    best_cands, total_cov, union_mask = coordinate_descent_refine(best_cands, t_grid, m_grid_all)
    print("联合遮蔽时长(坐标下降): %.6f s" % total_cov)

    
    best_cands, total_cov, union_mask = fill_gaps_adjust(best_cands, t_grid, m_grid_all)
    print("联合遮蔽时长(缺口填补): %.6f s" % total_cov)

    

    def _cand_params(c: Candidate):
        F0_i = FY[c.uav]
        theta_rad = math.radians(c.theta_deg)
        return F0_i, theta_rad, c.v, c.tau, c.delta

    def _single_intervals_refined(c: Candidate, dt: float = 0.02, eps: float = 1e-6):
        F0_i, theta_rad, v_i, t_drop, t_fuse = _cand_params(c)
        return fx.coverage_intervals(M1_0, MISSILE_SPEED, F0_i, theta_rad, v_i,
                                     t_drop, t_fuse, dt=dt, eps=eps,
                                     k_required=K_REQUIRED, points=fx.TARGET_POINTS_8)

    def _unionCovered_at(t: float, cands: List[Candidate]) -> bool:
        C_list = []
        for c in cands:
            F0_i, theta_rad, v_i, t_drop, t_fuse = _cand_params(c)
            t_boom = t_drop + t_fuse
            if (t < t_boom) or (t > t_boom + fx.cloud_effective_time):
                continue
            C = fx.cloud_center_at(F0_i, theta_rad, v_i, t_drop, t_fuse, t)
            C_list.append(C)
        if not C_list:
            return False
        M = fx.missile_pos(M1_0, MISSILE_SPEED, t)
        count = 0
        for P in fx.TARGET_POINTS_8:
            blocked = False
            for C in C_list:
                if fx.segment_point_min_dist(P, M, C) <= R_EFFECTIVE:
                    blocked = True
                    break
            if blocked:
                count += 1
                if count >= K_REQUIRED:
                    return True
        return False

    def _union_intervals_refined(cands: List[Candidate], dt: float = 0.02, eps: float = 1e-6) -> List[tuple]:
        """Use shared generalized union coverage for varied canisters to avoid duplication."""
        if not cands:
            return []
        can_list = []
        for c in cands:
            F0_i, theta_rad, v_i, t_drop, t_fuse = _cand_params(c)
            can_list.append({
                "F0": F0_i,
                "theta": theta_rad,
                "v": v_i,
                "t_drop": t_drop,
                "t_fuse": t_fuse,
            })
        return fx.union_coverage_intervals_varied(
            M1_0, MISSILE_SPEED, can_list,
            dt=dt, eps=eps, R=R_EFFECTIVE,
            points=fx.TARGET_POINTS_8, k_required=K_REQUIRED,
        )

    single_intervals = {c.uav: _single_intervals_refined(c) for c in best_cands}
    refined_union_intervals = _union_intervals_refined(best_cands)
    refined_union_total = float(sum(max(0.0, b - a) for a, b in refined_union_intervals))

    print("联合遮蔽时长(二分精修): %.6f s" % refined_union_total)

    plot_timeline(best_cands, union_mask, t_grid, out_png="coverage_timeline.png")
    print("已输出遮蔽时间线图：coverage_timeline.png")

    plot_topdown(best_cands, t_grid, out_png="topdown_plan.png")
    print("已输出俯视图：topdown_plan.png")

    rows_iv = []
    for c in best_cands:
        for (a, b) in single_intervals[c.uav]:
            rows_iv.append({"who": c.uav, "t_start": a, "t_end": b})
    for (a, b) in refined_union_intervals:
        rows_iv.append({"who": "UNION", "t_start": a, "t_end": b})
    df_iv = pd.DataFrame(rows_iv)
    df_iv.to_csv("coverage_intervals.csv", index=False, encoding="utf-8-sig")
    print("已导出遮蔽时间段（二分精修）：coverage_intervals.csv")

    rows_cn = []
    for c in best_cands:
        F0_i, theta_rad, v_i, t_drop, t_fuse = _cand_params(c)
        t_single = fx.total_coverage_time(
            M1_0, MISSILE_SPEED, F0_i, theta_rad, v_i,
            t_drop, t_fuse, dt=0.02, eps=1e-6,
            k_required=K_REQUIRED, points=fx.TARGET_POINTS_8,
        )
        rows_cn.append({
            '无人机编号': c.uav,
            '无人机运动方向': round(float(c.theta_deg), 3),
            '无人机运动速度 (m/s)': round(float(c.v), 3),
            '烟幕干扰弹投放点的x坐标 (m)': round(float(c.release_point[0]), 3),
            '烟幕干扰弹投放点的y坐标 (m)': round(float(c.release_point[1]), 3),
            '烟幕干扰弹投放点的z坐标 (m)': round(float(c.release_point[2]), 3),
            '烟幕干扰弹起爆点的x坐标 (m)': round(float(c.pe[0]), 3),
            '烟幕干扰弹起爆点的y坐标 (m)': round(float(c.pe[1]), 3),
            '烟幕干扰弹起爆点的z坐标 (m)': round(float(c.pe[2]), 3),
            '有效干扰时长 (s)': round(float(t_single), 6),
        })

    order = ['FY1', 'FY2', 'FY3']
    rows_cn_sorted = sorted(rows_cn, key=lambda r: order.index(r['无人机编号']) if r['无人机编号'] in order else 999)
    df_cn = pd.DataFrame(rows_cn_sorted, columns=[
        '无人机编号',
        '无人机运动方向',
        '无人机运动速度 (m/s)',
        '烟幕干扰弹投放点的x坐标 (m)',
        '烟幕干扰弹投放点的y坐标 (m)',
        '烟幕干扰弹投放点的z坐标 (m)',
        '烟幕干扰弹起爆点的x坐标 (m)',
        '烟幕干扰弹起爆点的y坐标 (m)',
        '烟幕干扰弹起爆点的z坐标 (m)',
        '有效干扰时长 (s)'
    ])

    import os
    _RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    out_excel = os.path.join(_RESULTS_DIR, 'result2.xlsx')
    out_csv = os.path.join(_RESULTS_DIR, 'result2.csv')

    try:
        df_cn.to_excel(out_excel, index=False)
        print(f'已按指定中文格式写出 {out_excel}')
    except Exception as e:
        print('[提示] 写 Excel 失败，改写 CSV:', e)
        df_cn.to_csv(out_csv, index=False, encoding='utf-8-sig')
        print(f'已写出结果到 {out_csv}')

if __name__ == '__main__':
    solve_p4()
