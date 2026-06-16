"""
通用函数库
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple, Dict, Any

import numpy as np

# 物理参数
g_default: float = 9.8
R_default: float = 10.0
vm_default: float = 300.0
cloud_sink_speed: float = 3.0
cloud_effective_time: float = 20.0

ORIGIN = np.array([0.0, 0.0, 0.0], dtype=float)

TARGET_POINTS_8 = np.array(
    [
        [ +7, 200 + 7,  0], [ -7, 200 + 7,  0],
        [ +7, 200 - 7,  0], [ -7, 200 - 7,  0],
        [ +7, 200 + 7, 10], [ -7, 200 + 7, 10],
        [ +7, 200 - 7, 10], [ -7, 200 - 7, 10],
    ],
    dtype=float,
)


 

@dataclass(frozen=True)
class Platform:
    pos0: np.ndarray  # 形状 (3,)
    speed: float      # 速度标量 (m/s)


 

def wrap_pi(theta: float) -> float:
    return math.atan2(math.sin(theta), math.cos(theta))


def unit_heading(theta: float) -> np.ndarray:
    return np.array([math.cos(theta), math.sin(theta), 0.0], dtype=float)


def missile_dir_to_origin(M0: np.ndarray) -> np.ndarray:
    d = ORIGIN - M0
    n = np.linalg.norm(d)
    if n == 0.0:
        return np.array([0.0, 0.0, 0.0])
    return d / n


def missile_pos(M0: np.ndarray, vm: float, t: float) -> np.ndarray:
    u_m = missile_dir_to_origin(M0)
    return M0 + vm * u_m * t


def uav_pos(F0: np.ndarray, theta: float, v: float, t: float) -> np.ndarray:
    uf = unit_heading(theta)
    p = F0 + v * uf * t
    p[2] = F0[2]
    return p


 

def boom_center(F0: np.ndarray, theta: float, v: float, t_drop: float, t_fuse: float,
                g: float = g_default) -> np.ndarray:
    uf = unit_heading(theta)
    P_drop = uav_pos(F0, theta, v, t_drop)
    v0 = v * uf
    dt = t_fuse
    C0 = P_drop + v0 * dt + 0.5 * np.array([0.0, 0.0, -g]) * (dt ** 2)
    return C0


def cloud_center_at(F0: np.ndarray, theta: float, v: float, t_drop: float, t_fuse: float,
                    t: float) -> np.ndarray:
    t_boom = t_drop + t_fuse
    C0 = boom_center(F0, theta, v, t_drop, t_fuse)
    return C0 + np.array([0.0, 0.0, -cloud_sink_speed]) * (t - t_boom)


 

def segment_point_min_dist(A: np.ndarray, B: np.ndarray, Q: np.ndarray) -> float:
    AB = B - A
    AB2 = float(np.dot(AB, AB))
    if AB2 == 0.0:
        return float(np.linalg.norm(Q - A))
    t = float(np.dot(Q - A, AB) / AB2)
    t = max(0.0, min(1.0, t))
    P = A + t * AB
    return float(np.linalg.norm(Q - P))


def is_point_blocked_at_time(
    M0: np.ndarray,
    vm: float,
    F0: np.ndarray,
    theta: float,
    v: float,
    t_drop: float,
    t_fuse: float,
    t: float,
    P: np.ndarray,
    R: float = R_default,
) -> bool:
    t_boom = t_drop + t_fuse
    if (t < t_boom) or (t > t_boom + cloud_effective_time):
        return False

    C = cloud_center_at(F0, theta, v, t_drop, t_fuse, t)
    M = missile_pos(M0, vm, t)
    return segment_point_min_dist(P, M, C) <= R


def covered_k_of_points(
    M0: np.ndarray,
    vm: float,
    F0: np.ndarray,
    theta: float,
    v: float,
    t_drop: float,
    t_fuse: float,
    t: float,
    points: np.ndarray = TARGET_POINTS_8,
    k_required: int = 8,
) -> bool:
    count = 0
    for P in points:
        if is_point_blocked_at_time(M0, vm, F0, theta, v, t_drop, t_fuse, t, P):
            count += 1
            if count >= k_required:
                return True
    return False


 

def refine_boundary(
    M0: np.ndarray,
    vm: float,
    F0: np.ndarray,
    theta: float,
    v: float,
    t_drop: float,
    t_fuse: float,
    t_lo: float,
    t_hi: float,
    rising: bool,
    eps: float = 1e-5,
) -> float:
    while t_hi - t_lo > eps:
        tm = 0.5 * (t_lo + t_hi)
        fm = covered_k_of_points(M0, vm, F0, theta, v, t_drop, t_fuse, tm)
        if rising:
            if fm:
                t_hi = tm
            else:
                t_lo = tm
        else:
            if fm:
                t_lo = tm
            else:
                t_hi = tm
    return 0.5 * (t_lo + t_hi)


def coverage_intervals(
    M0: np.ndarray,
    vm: float,
    F0: np.ndarray,
    theta: float,
    v: float,
    t_drop: float,
    t_fuse: float,
    dt: float = 0.02,
    eps: float = 1e-5,
    k_required: int = 8,
    points: np.ndarray = TARGET_POINTS_8,
) -> List[Tuple[float, float]]:
    t_boom = t_drop + t_fuse
    t_start = t_boom
    t_end = t_boom + cloud_effective_time

    intervals: List[Tuple[float, float]] = []
    if t_start >= t_end:
        return intervals

    def covered(t: float) -> bool:
        return covered_k_of_points(M0, vm, F0, theta, v, t_drop, t_fuse, t, points, k_required)

    t_prev = t_start
    prev_val = covered(t_prev)
    t = t_start + dt

    # 边界
    if prev_val:
        t_scan_prev = t_start
        t_scan = t_start + dt
        found_fall = False
        while t_scan <= t_end + 1e-12:
            val2 = covered(t_scan)
            if not val2:
                t_off = refine_boundary(M0, vm, F0, theta, v, t_drop, t_fuse,
                                        t_scan_prev, t_scan, rising=False, eps=eps)
                intervals.append((t_start, t_off))
                
                t = t_scan
                prev_val = False
                found_fall = True
                break
            t_scan_prev, t_scan = t_scan, t_scan + dt
        if not found_fall:
            intervals.append((t_start, t_end))
            return intervals

    while t <= t_end + 1e-12:
        val = covered(t)
        if (not prev_val) and val:
            # 上升沿
            t_on = refine_boundary(M0, vm, F0, theta, v, t_drop, t_fuse, t_prev, t, rising=True, eps=eps)
            # 下降沿
            t_scan_prev = t
            t_scan = t + dt
            found_fall = False
            while t_scan <= t_end + 1e-12:
                val2 = covered(t_scan)
                if not val2:
                    t_off = refine_boundary(M0, vm, F0, theta, v, t_drop, t_fuse, t_scan_prev, t_scan, rising=False, eps=eps)
                    intervals.append((t_on, t_off))
                    
                    t = t_scan
                    prev_val = False
                    found_fall = True
                    break
                t_scan_prev, t_scan = t_scan, t_scan + dt
            if not found_fall:
                intervals.append((t_on, t_end))
                return intervals
        t_prev, prev_val = t, val
        t += dt

    return intervals


def total_coverage_time(*args, **kwargs) -> float:
    ints = coverage_intervals(*args, **kwargs)
    return float(sum(max(0.0, b - a) for a, b in ints))


 

def compute_drop_and_boom(F0: np.ndarray, theta: float, v: float, t_drop: float, t_fuse: float) -> dict:
    P_drop = uav_pos(F0, theta, v, t_drop)
    C0 = boom_center(F0, theta, v, t_drop, t_fuse)
    t_boom = t_drop + t_fuse
    return {
        "uav_drop_point": P_drop,
        "boom_point": C0,
        "t_boom": t_boom,
    }


def evaluate_strategy(
    M0: np.ndarray,
    F0: np.ndarray,
    theta: float,
    v: float,
    t_drop: float,
    t_fuse: float,
    vm: float = vm_default,
    dt: float = 0.02,
    eps: float = 1e-5,
    k_required: int = 8,
    points: np.ndarray = TARGET_POINTS_8,
) -> dict:
    intervals = coverage_intervals(M0, vm, F0, theta, v, t_drop, t_fuse, dt=dt, eps=eps, k_required=k_required, points=points)
    total = float(sum(max(0.0, b - a) for a, b in intervals))
    info = compute_drop_and_boom(F0, theta, v, t_drop, t_fuse)
    return {
        "intervals": intervals,
        "total_time": total,
        **info,
    }


 

def covered_k_of_points_multi(
    M0: np.ndarray,
    vm: float,
    F0: np.ndarray,
    theta: float,
    v: float,
    t_drops: Sequence[float],
    t_fuses: Sequence[float],
    t: float,
    points: np.ndarray = TARGET_POINTS_8,
    k_required: int = 8,
    R: float = R_default,
) -> bool:
    # Precompute active clouds' centers at t
    C_list = []
    for td, tf in zip(t_drops, t_fuses):
        t_boom = td + tf
        if (t < t_boom) or (t > t_boom + cloud_effective_time):
            continue
        C = cloud_center_at(F0, theta, v, td, tf, t)
        C_list.append(C)
    if not C_list:
        return False

    M = missile_pos(M0, vm, t)

    count = 0
    for P in points:
        # if any cloud blocks this point
        blocked = False
        for C in C_list:
            if segment_point_min_dist(P, M, C) <= R:
                blocked = True
                break
        if blocked:
            count += 1
            if count >= k_required:
                return True
    return False


def coverage_intervals_multi(
    M0: np.ndarray,
    vm: float,
    F0: np.ndarray,
    theta: float,
    v: float,
    t_drops: Sequence[float],
    t_fuses: Sequence[float],
    dt: float = 0.02,
    eps: float = 1e-5,
    k_required: int = 8,
    points: np.ndarray = TARGET_POINTS_8,
) -> List[Tuple[float, float]]:
    if len(t_drops) == 0:
        return []
    t_booms = [td + tf for td, tf in zip(t_drops, t_fuses)]
    t_start = min(t_booms)
    t_end = max(b + cloud_effective_time for b in t_booms)
    if t_start >= t_end:
        return []

    def covered(t: float) -> bool:
        return covered_k_of_points_multi(M0, vm, F0, theta, v, t_drops, t_fuses, t,
                                         points=points, k_required=k_required)

    intervals: List[Tuple[float, float]] = []
    t_prev = t_start
    prev_val = covered(t_prev)
    t = t_start + dt

    # 边界
    if prev_val:
        t_scan_prev = t_start
        t_scan = t_start + dt
        found_fall = False
        while t_scan <= t_end + 1e-12:
            val2 = covered(t_scan)
            if not val2:
                # falling boundary via generic bisection
                lo, hi = t_scan_prev, t_scan
                while hi - lo > eps:
                    mid = 0.5 * (lo + hi)
                    if covered(mid):
                        lo = mid
                    else:
                        hi = mid
                t_off = 0.5 * (lo + hi)
                intervals.append((t_start, t_off))
                t = t_scan
                prev_val = False
                found_fall = True
                break
            t_scan_prev, t_scan = t_scan, t_scan + dt
        if not found_fall:
            intervals.append((t_start, t_end))
            return intervals

    while t <= t_end + 1e-12:
        val = covered(t)
        if (not prev_val) and val:
            # 上升沿
            lo, hi = t_prev, t
            while hi - lo > eps:
                mid = 0.5 * (lo + hi)
                if covered(mid):
                    hi = mid
                else:
                    lo = mid
            t_on = 0.5 * (lo + hi)

            # 下降沿
            t_scan_prev = t
            t_scan = t + dt
            found_fall = False
            while t_scan <= t_end + 1e-12:
                val2 = covered(t_scan)
                if not val2:
                    # falling in [t_scan_prev, t_scan] — generic bisection
                    lo, hi = t_scan_prev, t_scan
                    while hi - lo > eps:
                        mid = 0.5 * (lo + hi)
                        if covered(mid):
                            lo = mid
                        else:
                            hi = mid
                    t_off = 0.5 * (lo + hi)
                    intervals.append((t_on, t_off))
                    # continue after t_off
                    t = t_scan
                    prev_val = False
                    found_fall = True
                    break
                t_scan_prev, t_scan = t_scan, t_scan + dt
            if not found_fall:
                intervals.append((t_on, t_end))
                return intervals
        t_prev, prev_val = t, val
        t += dt

    return intervals


def total_coverage_time_multi(*args, **kwargs) -> float:
    ints = coverage_intervals_multi(*args, **kwargs)
    return float(sum(max(0.0, b - a) for a, b in ints))


 

def p1_defaults():
    M0 = np.array([20000.0, 0.0, 2000.0], dtype=float)
    F0 = np.array([17800.0, 0.0, 1800.0], dtype=float)
    theta = math.pi                 # heading toward -x (from x=17800 to origin)
    v = 120.0
    t_drop = 1.5
    t_fuse = 3.6
    return {
        "M0": M0,
        "F0": F0,
        "theta": theta,
        "v": v,
        "t_drop": t_drop,
        "t_fuse": t_fuse,
        "vm": vm_default,
        "points": TARGET_POINTS_8,
    }


def p1_total_coverage_time(dt: float = 0.01, eps: float = 1e-6) -> float:
    cfg = p1_defaults()
    return total_coverage_time(
        cfg["M0"], cfg["vm"], cfg["F0"], cfg["theta"], cfg["v"], cfg["t_drop"], cfg["t_fuse"],
        dt=dt, eps=eps, k_required=8, points=cfg["points"],
    )


 

def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v
    return v / n


def missile_pos_grid(M0: np.ndarray, vm: float, t_grid: np.ndarray) -> np.ndarray:
    u = missile_dir_to_origin(M0)
    return M0[None, :] + vm * u[None, :] * t_grid[:, None]


def heading_unit_deg(theta_deg: float) -> np.ndarray:
    th = math.radians(theta_deg)
    return np.array([math.cos(th), math.sin(th), 0.0], dtype=float)


def angle_to_target_deg(F0: np.ndarray, target_xy: Tuple[float, float] = (0.0, 200.0)) -> float:
    tx, ty = target_xy
    vec = np.array([tx - F0[0], ty - F0[1], 0.0], dtype=float)
    return math.degrees(math.atan2(float(vec[1]), float(vec[0])))


def line_point(A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    return A + alpha * (B - A)


def lateral_offsets(dir_vec_xy: np.ndarray,
                    radii: Sequence[float],
                    angles_deg: Sequence[float]) -> List[np.ndarray]:
    res: List[np.ndarray] = []
    d = np.array([dir_vec_xy[0], dir_vec_xy[1]], dtype=float)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        perp = np.array([0.0, 0.0])
        fwd = np.array([1.0, 0.0])
    else:
        perp = np.array([-d[1] / n, d[0] / n])
        fwd = d / n
    for r in radii:
        if r <= 1e-12:
            res.append(np.array([0.0, 0.0, 0.0]))
        else:
            for ang in angles_deg:
                rad = math.radians(float(ang))
                v_xy = (math.cos(rad) * perp + math.sin(rad) * fwd) * r
                res.append(np.array([v_xy[0], v_xy[1], 0.0]))
    return res


def mask_to_intervals(mask: np.ndarray, t_grid: np.ndarray) -> List[Tuple[float, float]]:
    """将布尔掩码转换为区间列表 [start, end]。"""
    if len(mask) == 0:
        return []
    dif = np.diff(mask.astype(int))
    starts = np.where(dif == 1)[0] + 1
    ends = np.where(dif == -1)[0]
    if mask[0]:
        starts = np.r_[0, starts]
    if mask[-1]:
        ends = np.r_[ends, len(mask) - 1]
    intervals: List[Tuple[float, float]] = []
    for s, e in zip(starts, ends):
        t0 = float(t_grid[s])
        t1 = float(t_grid[min(e + 1, len(t_grid) - 1)])
        intervals.append((t0, t1))
    return intervals


# -------- 多无人机/多弹并集（通用不同航迹） --------------

def union_covered_at_varied(
    M0: np.ndarray,
    vm: float,
    canisters: Sequence[Dict[str, Any]],
    t: float,
    R: float = R_default,
    points: np.ndarray = TARGET_POINTS_8,
    k_required: int = 8,
) -> bool:
    C_list = []
    for c in canisters:
        F0 = c["F0"]; theta = c["theta"]; v = c["v"]; td = c["t_drop"]; tf = c["t_fuse"]
        t_boom = float(td + tf)
        if (t < t_boom) or (t > t_boom + cloud_effective_time):
            continue
        C_list.append(cloud_center_at(F0, theta, v, td, tf, t))
    if not C_list:
        return False

    M = missile_pos(M0, vm, t)
    count = 0
    for P in points:
        blocked = False
        for C in C_list:
            if segment_point_min_dist(P, M, C) <= R:
                blocked = True
                break
        if blocked:
            count += 1
            if count >= k_required:
                return True
    return False


def union_coverage_intervals_varied(
    M0: np.ndarray,
    vm: float,
    canisters: Sequence[Dict[str, Any]],
    dt: float = 0.02,
    eps: float = 1e-5,
    R: float = R_default,
    points: np.ndarray = TARGET_POINTS_8,
    k_required: int = 8,
) -> List[Tuple[float, float]]:
    if not canisters:
        return []
    t_booms = [float(c["t_drop"] + c["t_fuse"]) for c in canisters]
    t_start = float(min(t_booms))
    t_end = float(max(b + cloud_effective_time for b in t_booms))
    if t_start >= t_end:
        return []

    def covered(t: float) -> bool:
        return union_covered_at_varied(M0, vm, canisters, t, R=R, points=points, k_required=k_required)

    intervals: List[Tuple[float, float]] = []
    t_prev = t_start
    prev_val = covered(t_prev)
    t = t_start + dt

    # 边界情况
    if prev_val:
        t_scan_prev = t_start
        t_scan = t_start + dt
        found_fall = False
        while t_scan <= t_end + 1e-12:
            val2 = covered(t_scan)
            if not val2:
                lo, hi = t_scan_prev, t_scan
                while hi - lo > eps:
                    mid = 0.5 * (lo + hi)
                    if covered(mid):
                        lo = mid
                    else:
                        hi = mid
                t_off = 0.5 * (lo + hi)
                intervals.append((t_start, t_off))
                t = t_scan
                prev_val = False
                found_fall = True
                break
            t_scan_prev, t_scan = t_scan, t_scan + dt
        if not found_fall:
            intervals.append((t_start, t_end))
            return intervals

    while t <= t_end + 1e-12:
        val = covered(t)
        if (not prev_val) and val:
            lo, hi = t_prev, t
            while hi - lo > eps:
                mid = 0.5 * (lo + hi)
                if covered(mid):
                    hi = mid
                else:
                    lo = mid
            t_on = 0.5 * (lo + hi)

            t_scan_prev = t
            t_scan = t + dt
            found_fall = False
            while t_scan <= t_end + 1e-12:
                val2 = covered(t_scan)
                if not val2:
                    lo, hi = t_scan_prev, t_scan
                    while hi - lo > eps:
                        mid = 0.5 * (lo + hi)
                        if covered(mid):
                            lo = mid
                        else:
                            hi = mid
                    t_off = 0.5 * (lo + hi)
                    intervals.append((t_on, t_off))
                    t = t_scan
                    prev_val = False
                    found_fall = True
                    break
                t_scan_prev, t_scan = t_scan, t_scan + dt
            if not found_fall:
                intervals.append((t_on, t_end))
                return intervals
        t_prev, prev_val = t, val
        t += dt

    return intervals


def union_total_coverage_time_varied(*args, **kwargs) -> float:
    """通用并集区间总时长。"""
    ints = union_coverage_intervals_varied(*args, **kwargs)
    return float(sum(max(0.0, b - a) for a, b in ints))
