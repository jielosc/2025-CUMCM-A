 

from __future__ import annotations
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from tqdm import tqdm


try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
except Exception:
    plt = None
    Circle = None

import functions as fx

 
RUN_TS = time.strftime('%Y%m%d_%H%M%S', time.localtime())
OUT_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
RUN_DIR = os.path.join(OUT_ROOT, f'run_{RUN_TS}')
try:
    os.makedirs(RUN_DIR, exist_ok=True)
except Exception:
    pass
os.environ.setdefault('MPLCONFIGDIR', os.path.join(RUN_DIR, 'mpl_cache'))

 
def _set_zh_font():
    try:
        import matplotlib
        fonts = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'Arial Unicode MS']
        matplotlib.rcParams['font.sans-serif'] = fonts + list(matplotlib.rcParams.get('font.sans-serif', []))
        matplotlib.rcParams['axes.unicode_minus'] = False
    except Exception:
        pass

 
G = float(getattr(fx, 'g_default', 9.8))
CLOUD_R = float(getattr(fx, 'R_default', 10.0))
CLOUD_LIFETIME = float(getattr(fx, 'cloud_effective_time', 20.0))
CLOUD_SINK = float(getattr(fx, 'cloud_sink_speed', 3.0))
MISSILE_SPEED = float(getattr(fx, 'vm_default', 300.0))
 
T_MAX_FACTOR = 0.75
CLOUD_R = float(getattr(fx, 'R_default', 10.0))
CLOUD_LIFETIME = float(getattr(fx, 'cloud_effective_time', 20.0))
CLOUD_SINK = float(getattr(fx, 'cloud_sink_speed', 3.0))
TARGET_POINTS = getattr(fx, 'TARGET_POINTS_8', np.array([
    [ +7, 207,  0], [ -7, 207,  0], [ +7, 193,  0], [ -7, 193,  0],
    [ +7, 207, 10], [ -7, 207, 10], [ +7, 193, 10], [ -7, 193, 10],
], dtype=float))
K_REQUIRED = 8

O = np.array([0.0, 0.0, 0.0])
PT = np.array([0.0, 200.0, 5.0])

 
M_INIT: Dict[str, np.ndarray] = {
    'M1': np.array([20000.0,     0.0, 2000.0]),
    'M2': np.array([19000.0,   600.0, 2100.0]),
    'M3': np.array([18000.0,  -600.0, 1900.0]),
}
FY_INIT: Dict[str, np.ndarray] = {
    'FY1': np.array([17800.0,     0.0, 1800.0]),
    'FY2': np.array([12000.0,  1400.0, 1400.0]),
    'FY3': np.array([ 6000.0, -3000.0,  700.0]),
    'FY4': np.array([11000.0,  2000.0, 1800.0]),
    'FY5': np.array([13000.0, -2000.0, 1300.0]),
}

 
DT_coarse  = 0.1  # 候选评估步长（较粗，用于贪心与打分）
DT = 0.1
REFINE_DT = 0.02
REFINE_EPS = 1e-6

 
HEADING_OFFSETS_DEG = [-45, -30, -15, 0, 15, 30, 45]
SPEED_GRID = [70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0]
ALPHAS = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
T_ALIGN_STEP = 5.0
T_ALIGN_START = 5.0
OFFSET_RADII = [0.0, 50.0, 100.0, 150.0]
OFFSET_ANGLES_DEG = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

TOP_K_PER_UAV = 100
USE_PARALLEL = True
PARALLEL_BACKEND = 'thread'
MAX_WORKERS = None
 
AUTO_SHARDS_PER_UAV = True
SHARDS_PER_UAV = None
SHARD_SIZE = 8
import os
 
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from typing import Iterable

 
def _resolve_workers(max_workers: int | None) -> int:
    n = max_workers or (os.cpu_count() or 4)
    return max(1, min(n, 8))

def _make_executor(backend: str, max_workers: int | None):
    mw = _resolve_workers(max_workers)
    if backend == 'process':
        try:
            return ProcessPoolExecutor(max_workers=mw), 'process'
        except Exception as e:
            print(f"[提示] 进程池不可用，切换线程池：{e}")
            return ThreadPoolExecutor(max_workers=mw), 'thread'
    else:
        return ThreadPoolExecutor(max_workers=mw), 'thread'

 
def _dist_xy(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))

def _lateral_distance_to_line(point_xy: np.ndarray, A_xy: np.ndarray, B_xy: np.ndarray) -> float:
    v = B_xy - A_xy
    if np.allclose(v, 0.0):
        return float(np.linalg.norm(point_xy - A_xy))
    return float(abs(np.cross(v, point_xy - A_xy)) / (np.linalg.norm(v) + 1e-12))

 
MANUAL_GRID = {
    'FY1': {
        # 以指向(0,200)为基准，需要朝东（≈0°）航向，因此加入 ~-180° 等偏移
        'heading_offsets': [-180, -150, -120, -90, -60, -30, 0],
        'speeds': [110.0, 120.0, 130.0, 140.0],
        # 贴近 M(t) 一侧，使用更靠近 1 的 alpha 扫描
        'alphas': [0.80, 0.90, 0.95],
        # 横向微调保持与云团半径同量级
        'offset_radii': [0.0, 10.0, 20.0, 30.0],
        'offset_angles': [0, 45, 90, 135, 180, 225, 270, 315],
        # 让对齐更早更密一点
        't_align_step': 3.0,
        't_align_start': 0.0,
        # 与全局一致，若仍稀少可适当上调到 0.85（注意评估时间网格仍由全局控制）
        'tmax_factor': 0.75,
    },
    # 'FY2': {  # 远且在导弹侧：增加 180° 选项、放宽 α 到中段、略放宽时间窗口
    #     'heading_offsets': [-180, -150, -120, -90, -60, -30, 0, 15],
    #     'speeds': [110.0, 120.0, 130.0, 140.0],
    #     'alphas': [0.30, 0.45, 0.60, 0.80, 0.90],
    #     'offset_radii': [0.0, 10.0, 20.0, 30.0],
    #     'offset_angles': [0, 45, 90, 135, 180, 225, 270, 315],
    #     't_align_step': 3.0,
    #     't_align_start': 2.0,
    #     'tmax_factor': 0.90,
    # },
    # 'FY3': {
    #     'heading_offsets': [15, 30, 45],
    #     'speeds': [80.0, 90.0, 100.0, 110.0],
    #     'alphas': [0.30, 0.45, 0.60, 0.80, 0.90],
    #     'offset_radii': [0.0, 10.0, 20.0, 30.0, 45.0],
    #     'offset_angles': [0, 45, 90, 135, 180, 225, 270, 315],
    #     't_align_step': 3.0,
    #     't_align_start': 0.0,
    #     'tmax_factor': 0.80,
    # },
    # 'FY4': {
    #     'heading_offsets': [-60, -45, -30, -15],
    #     'speeds': [90.0, 100.0, 110.0, 120.0],
    #     'alphas': [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    #     'offset_radii': [0.0, 15.0, 30.0, 45.0],
    #     'offset_angles': [0, 45, 90, 135, 180, 225, 270, 315],
    #     't_align_step': 3.0,
    #     't_align_start': 0.0,
    #     'tmax_factor': 0.80,
    # },
    # 'FY5': {
    #     'heading_offsets': [120, 90, 60, 30],
    #     'speeds': [100.0, 110.0, 120.0, 130.0, 140.0],
    #     'alphas': [0.35, 0.50, 0.65, 0.80, 0.90],
    #     'offset_radii': [0.0, 10.0, 20.0, 30.0],
    #     'offset_angles': [0, 45, 90, 135, 180, 225, 270, 315],
    #     't_align_step': 3.0,
    #     't_align_start': 0.0,
    #     'tmax_factor': 0.85,
    # },
}
 

MANUAL_ONLY: bool = True

_ALLOWED_PARAM_KEYS = {
    'heading_offsets', 'speeds', 'alphas', 'offset_radii', 'offset_angles', 't_align_step', 't_align_start', 'tmax_factor'
}

def set_manual_grid(uav_name: str, **kwargs) -> None:
    """便捷接口：在代码/交互调试时动态设置手动网格。
    用法示例：
        set_manual_grid('FY3', heading_offsets=[-30,0,30], speeds=[90,110], t_align_step=3.0)
    """
    unknown = [k for k in kwargs if k not in _ALLOWED_PARAM_KEYS]
    if unknown:
        raise ValueError(f"未知手动参数键: {unknown}; 允许: {_ALLOWED_PARAM_KEYS}")
    MANUAL_GRID[uav_name] = dict(kwargs)

def get_personalized_params(uav_name: str, F0: np.ndarray) -> dict:
    """
    依据无人机与(PT->O)视线/目标的相对关系，自适应设置搜索离散：
    - 远距离：航向更集中、偏高速、α较粗；近距离：航向更发散、含低速、α更细；
    - 侧偏大：横向偏移半径更大；侧偏小：半径更小；
    - 近距离：更小的 t_align 步长以细化时间对齐。
    """
    # 计算与视线/目标的相对几何量
    D = _dist_xy(F0, PT)
    lineA = PT[:2]
    lineB = O[:2] + 1e-9  # 防零向量
    L = _lateral_distance_to_line(F0[:2], lineA, lineB)

    manual = MANUAL_GRID.get(uav_name)

    # 基础网格（当 MANUAL_ONLY 且存在手动配置时，以全局默认作为基底；否则用自适应规则）
    if MANUAL_ONLY and manual is not None:
        # 以全局默认为基底（不做距离自适应），便于严格手动控制
        heading_offsets = list(HEADING_OFFSETS_DEG)
        speeds = list(SPEED_GRID)
        alphas = list(ALPHAS)
        t_align_step = float(T_ALIGN_STEP)
        t_align_start = float(T_ALIGN_START)
        offset_radii = list(OFFSET_RADII)
        offset_angles = list(OFFSET_ANGLES_DEG)
    else:
        # —— 距离自适应：依据 D/L 设置网格 —— #
        if D > 12000:
            heading_offsets = [-15, 0, 15]
            speeds = [110.0, 120.0, 130.0, 140.0]
        elif D > 8000:
            heading_offsets = [-30, -15, 0, 15, 30]
            speeds = [100.0, 110.0, 120.0, 130.0]
        elif D > 4000:
            heading_offsets = [-45, -30, -15, 0, 15, 30, 45]
            speeds = [80.0, 90.0, 100.0, 110.0, 120.0]
        else:
            heading_offsets = [-60, -45, -30, -15, 0, 15, 30, 45, 60]
            speeds = [70.0, 80.0, 90.0, 100.0, 110.0]

        if D <= 6000:
            alphas = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
            t_align_step = 3.0
            t_align_start = 2.0
        elif D <= 12000:
            alphas = [0.30, 0.40, 0.50, 0.60, 0.70]
            t_align_step = 4.0
            t_align_start = 4.0
        else:
            alphas = [0.35, 0.50, 0.65]
            t_align_step = 5.0
            t_align_start = 5.0

        if L > 1500:
            offset_radii = [0.0, 100.0, 200.0, 300.0]
        elif L > 500:
            offset_radii = [0.0, 50.0, 100.0, 150.0]
        else:
            offset_radii = [0.0, 25.0, 50.0, 75.0]
        offset_angles = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

    base = {
        "heading_offsets": heading_offsets,
        "speeds": speeds,
        "alphas": alphas,
        "offset_radii": offset_radii,
        "offset_angles": offset_angles,
        "t_align_step": t_align_step,
        "t_align_start": t_align_start,
        "tmax_factor": T_MAX_FACTOR,
    }

    # FAST 模式下收缩航向/速度网格以提速
    if FAST_MODE:
        base["heading_offsets"] = list(FAST_HEADING_OFFSETS_DEG)
        base["speeds"] = list(FAST_SPEED_GRID)

    # 应用手动覆盖（仅覆盖传入的键）
    if manual is not None:
        for k, v in manual.items():
            if k in _ALLOWED_PARAM_KEYS and v is not None:
                base[k] = v
    return base

# 构建某 UAV 的完整(θ,v)轨迹列表
def _grid_tracks_for_uav(theta0: float, heading_offsets: List[float], speeds: List[float]) -> List[Tuple[float, float]]:
    """构建某 UAV 的完整(θ,v)轨迹列表（个性化）。"""
    headings = [theta0 + d for d in heading_offsets]
    pairs: List[Tuple[float, float]] = []
    for th in headings:
        for v in speeds:
            pairs.append((float(th), float(v)))
    return pairs


# 分片 worker：仅处理给定 UAV 的一部分 (θ,v) 轨迹，并返回该分片的 Top-K 候选。
def _gen_candidates_for_uav_shard(args) -> Tuple[str, int, List['Candidate']]:
    """分片 worker：仅处理给定 UAV 的一部分 (θ,v) 轨迹，并返回该分片的 Top-K 候选。
    返回 (uav_name, shard_idx, top_list)。
    """
    (uav_name, F0, t_grid_by_msl, top_k, shard_tracks, shard_idx, shard_total, params) = args
    start_ts = time.time()
    vprint(f"[{uav_name}][分片{shard_idx+1}/{shard_total}] 开始：轨迹数={len(shard_tracks)}…", level=1)

    # 个性化参数（该分片共享同一 UAV 的参数）

    # 小顶堆维护 Top-K（带序号避免相等比较 Candidate）
    heap: List[Tuple[Tuple[float, float], int, Candidate]] = []
    push = heapq.heappush
    rep = heapq.heapreplace
    seq = 0

    total_cands = 0
    best_seen: Tuple[float, float] = (0.0, 0.0)
    done = 0
    for th, v in shard_tracks:
        cands = _gen_candidates_for_track((uav_name, F0, float(th), float(v), t_grid_by_msl, params))
        total_cands += len(cands)
        for c in cands:
            key = stage1_score(c)
            seq += 1
            if len(heap) < top_k:
                push(heap, (key, seq, c))
            else:
                if key > heap[0][0]:
                    rep(heap, (key, seq, c))
            if key > best_seen:
                best_seen = key
        done += 1
        if PROGRESS_VERBOSE >= 2 and (done % PROGRESS_EVERY_TRACK == 0 or done == len(shard_tracks)):
            elapsed = time.time() - start_ts
            vprint(
                f"  [{uav_name}][分片{shard_idx+1}/{shard_total}] 轨迹 {done}/{len(shard_tracks)} 累计候选={total_cands} 堆中TopK={len(heap)} best={best_seen} {elapsed:.1f}s",
                level=2,
            )

    top = [c for _, _, c in heap]
    top.sort(key=lambda x: stage1_score(x), reverse=True)
    elapsed = time.time() - start_ts
    vprint(f"[{uav_name}][分片{shard_idx+1}/{shard_total}] 完成：Top-K={len(top)} 最优={stage1_score(top[0]) if top else (0.0,0.0)} 候选总数={total_cands} 用时{elapsed:.1f}s", level=1)
    return (uav_name, shard_idx, top)

# 组合阶段的目标：'maxmin' 或 'sum'

OBJECTIVE = 'sum'  # 先用 'sum' 铺量，如需公平性再切回 'maxmin'
FORCE_THREE_PER_UAV = True

# 阶段 I 的候选排序方式：'sum' 只看总时长，或 'minsum' 看 (min_T, sum_T)
STAGE1_SCORE_MODE = 'sum'

def stage1_score(c: 'Candidate') -> Tuple[float, float]:
    """用于阶段 I 的统一打分键：
    - 'sum': 返回 (0.0, sum_T)，仅按总时长排序；
    - 'minsum': 返回 (min_T, sum_T)。
    """
    if not c.time_by_missile:
        return (0.0, 0.0)
    vals = list(c.time_by_missile.values())
    if STAGE1_SCORE_MODE == 'sum':
        return (0.0, float(sum(vals)))
    else:
        return (float(min(vals)), float(sum(vals)))

# 快速模式：减少 (θ,v) 与几何网格规模以显著提速；需要更高精度时可设为 False
FAST_MODE = True
FAST_HEADING_OFFSETS_DEG = [-30, 0, 30]
FAST_SPEED_GRID = [80.0, 100.0, 120.0]

# 进度显示详尽程度：0=静默，1=关键节点，2=详细

PROGRESS_VERBOSE = 2
# 每隔多少条(θ,v)轨迹打印一次 UAV 内部进度
PROGRESS_EVERY_TRACK = 4

# 日志
LOG_TO_FILE = True
LOG_FILE = os.path.join(RUN_DIR, 'P5_run.log')

def _write_logfile(msg: str) -> None:
    if not LOG_TO_FILE:
        return
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(msg.rstrip('\n') + '\n')
    except Exception:
        pass

def vprint(msg: str, level: int = 1) -> None:
    if PROGRESS_VERBOSE >= level:
        print(msg, flush=True)
    _write_logfile(msg)

# 工具

def unit(v: np.ndarray) -> np.ndarray:
    """Delegate to shared normalization."""
    return fx.unit(v)


def missile_pos_grid(M0: np.ndarray, vm: float, t_grid: np.ndarray) -> np.ndarray:
    """Vectorized missile positions using shared helper."""
    return fx.missile_pos_grid(M0, vm, t_grid)


def angle_to_target_deg(F0: np.ndarray) -> float:
    """Use shared angle-to-target helper (defaults to (0,200))."""
    return fx.angle_to_target_deg(F0, target_xy=(0.0, 200.0))


def heading_unit(theta_deg: float) -> np.ndarray:
    return fx.heading_unit_deg(theta_deg)


def line_point(A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    return fx.line_point(A, B, alpha)



def lateral_offsets(dir_vec_xy: np.ndarray) -> List[np.ndarray]:
    """横向偏移：包装 shared helper，并去除 r=0 的重复角度以减枝。"""
    offs = list(fx.lateral_offsets(dir_vec_xy, OFFSET_RADII, OFFSET_ANGLES_DEG))
    uniq: List[np.ndarray] = []
    zero_taken = False
    for o in offs:
        if np.allclose(o[:2], 0.0, atol=1e-9):
            if zero_taken:
                continue
            zero_taken = True
        uniq.append(o)
    return uniq

# 自定义横向偏移（按 UAV 个性化半径/角度）
def lateral_offsets_custom(dir_vec_xy: np.ndarray, radii: List[float], angles_deg: List[float]) -> List[np.ndarray]:
    offs = list(fx.lateral_offsets(dir_vec_xy, radii, angles_deg))
    uniq: List[np.ndarray] = []
    zero_taken = False
    for o in offs:
        if np.allclose(o[:2], 0.0, atol=1e-9):
            if zero_taken:
                continue
            zero_taken = True
        uniq.append(o)
    return uniq


# 俯视图

def plot_topdown(chosen: List['Candidate'],
                 save_path: str | None = None,
                 show: bool = False) -> None:
    """绘制俯视图（x-y 平面）：无人机航迹、导弹路径、投放点与引爆点。
    - 导弹路径：起点->原点的直线；
    - 无人机航迹：从初始点到该机所用到的最大时刻的末端点；
    - 投放点：圆点标注；引爆点：星形标注；
    - 真目标（0,200）画半径7m 的圆，假目标在原点画十字。
    """
    if plt is None:
        print('[提示] 未安装 matplotlib，无法生成俯视图。')
        return
    if save_path is None:
        save_path = os.path.join(RUN_DIR, 'topdown.png')
    _set_zh_font()
    fig, ax = plt.subplots(figsize=(10, 8))

    # 1) 导弹路径（起点 -> 原点）
    for name, M0 in M_INIT.items():
        ax.plot([M0[0], 0.0], [M0[1], 0.0], linewidth=1.5, label=f'导弹{name}路径')
        ax.scatter([M0[0]], [M0[1]], marker='x', s=40)

    # 2) 无人机航迹 + 初始点
    # 始终显示全部 5 架无人机的初始点，并加文字标注
    for uav, F0 in FY_INIT.items():
        rels = [c for c in chosen if c.uav == uav]
        ax.scatter([F0[0]], [F0[1]], marker='^', s=50, label=f'{uav} 初始')
        # 就地标注无人机编号，避免与点重叠采用像素偏移
        ax.annotate(uav, xy=(F0[0], F0[1]), xytext=(8, 6), textcoords='offset points', fontsize=9,
                    ha='left', va='bottom')
        if rels:
            # 该机使用的统一航迹（由约束保证一致）
            th = rels[0].theta_deg
            v = rels[0].v
            u = heading_unit(th)
            t_end = max([max(c.tau, c.te) for c in rels])
            P_end = F0[:2] + v * u[:2] * t_end
            ax.plot([F0[0], P_end[0]], [F0[1], P_end[1]], '--', linewidth=1.2, label=f'{uav} 航迹')

    # 3) 投放点与引爆点
    if chosen:
        xs_rel = [float(c.release_point[0]) for c in chosen]
        ys_rel = [float(c.release_point[1]) for c in chosen]
        xs_exp = [float(c.explode_point[0]) for c in chosen]
        ys_exp = [float(c.explode_point[1]) for c in chosen]
        ax.scatter(xs_rel, ys_rel, marker='o', s=36, edgecolors='black', linewidths=0.5, label='投放点')
        ax.scatter(xs_exp, ys_exp, marker='*', s=80, label='引爆点')

    # 4) 目标示意
    # 真目标中心 (0,200)，半径7m
    if Circle is not None:
        tgt = Circle((0.0, 200.0), radius=7.0, fill=False, linestyle='--', linewidth=1.2, label='真目标 R=7m')
        ax.add_patch(tgt)
    ax.scatter([0.0], [0.0], marker='+', s=80, label='假目标 (原点)')

    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle=':', linewidth=0.8)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('俯视图：无人机/导弹路径、投放点与引爆点')
    # 将图例移到图外底部，避免遮挡图形
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=True, fontsize=9)
    plt.subplots_adjust(bottom=0.2)

    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
    print(f'已保存俯视图到 {save_path}')

# 时间轴条形图
def plot_missile_timeline(intervals_by: Dict[str, List[Tuple[float, float]]],
                          tmax_by: Dict[str, float],
                          out_png: str = 'missile_coverage_timeline.png') -> None:
    if plt is None:
        print('[提示] 未安装 matplotlib，无法生成时间轴条形图。')
        return
    _set_zh_font()
    lanes = [k for k in ['M1', 'M2', 'M3'] if k in intervals_by] or list(intervals_by.keys())
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ymap = {lanes[i]: i for i in range(len(lanes))}
    ax.set_ylim(-0.8, len(lanes) - 0.2)
    ax.set_yticks(list(ymap.values()))
    ax.set_yticklabels(lanes)
    xmax = max([tmax_by.get(k, 0.0) for k in lanes] + [0.0])
    if xmax <= 0:
        # 兜底：用区间上界的最大值
        xmax = max((max((b for (a, b) in v), default=0.0) for v in intervals_by.values()), default=0.0)
    ax.set_xlim(0.0, max(1.0, xmax))
    ax.set_xlabel('时间（秒）')
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)
    for name in lanes:
        for (t0, t1) in intervals_by.get(name, []):
            ax.hlines(ymap[name], t0, t1, linewidth=8)
    ax.set_title('导弹遮蔽时间轴（横条=遮蔽）')
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# 结果缓存
ENABLE_CACHE = True
CACHE_DIR = os.path.join(RUN_DIR, 'cache_p5')

import hashlib, json

def _ensure_dir(path: str) -> None:
    try:
        os.makedirs(path, exist_ok=True)
    except Exception:
        pass

# 将 numpy/对象转为可 JSON 序列化
def _to_jsonable(obj):
    import numpy as _np
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set,)):
        return sorted(list(obj))
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode('utf-8', errors='ignore')
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj

def _run_signature(extra: dict | None = None) -> str:
    base = {
        'T_MAX_FACTOR': T_MAX_FACTOR,
        'DT': DT,
        'REFINE_DT': REFINE_DT,
        'REFINE_EPS': REFINE_EPS,
        'HEADING_OFFSETS_DEG': HEADING_OFFSETS_DEG,
        'SPEED_GRID': SPEED_GRID,
        'ALPHAS': ALPHAS,
        'OFFSET_RADII': OFFSET_RADII,
        'OFFSET_ANGLES_DEG': OFFSET_ANGLES_DEG,
        'TOP_K_PER_UAV': TOP_K_PER_UAV,
        'OBJECTIVE': OBJECTIVE,
        'FORCE_THREE_PER_UAV': FORCE_THREE_PER_UAV,
        'STAGE1_SCORE_MODE': STAGE1_SCORE_MODE,
        'FAST_MODE': FAST_MODE,
        'MANUAL_ONLY': MANUAL_ONLY,
        'MANUAL_GRID': MANUAL_GRID,
        'M_INIT': _to_jsonable(M_INIT),
        'FY_INIT': _to_jsonable(FY_INIT),
    }
    if extra:
        base.update(extra)
    blob = json.dumps(_to_jsonable(base), sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.md5(blob).hexdigest()

import pickle

def _cache_path(kind: str, sig: str) -> str:
    _ensure_dir(CACHE_DIR)
    return os.path.join(CACHE_DIR, f'{kind}_{sig}.pkl')

def cache_save(kind: str, sig: str, obj) -> None:
    try:
        path = _cache_path(kind, sig)
        with open(path, 'wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        vprint(f'[缓存] 保存 {kind} -> {path}')
    except Exception as e:
        vprint(f'[缓存] 保存失败 {kind}: {e}', level=1)

def cache_load(kind: str, sig: str):
    try:
        path = _cache_path(kind, sig)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                obj = pickle.load(f)
            vprint(f'[缓存] 命中 {kind} <- {path}')
            return obj
    except Exception as e:
        vprint(f'[缓存] 读取失败 {kind}: {e}', level=1)
    return None

# 候选与评估

@dataclass
class Candidate:
    uav: str
    theta_deg: float
    v: float
    tau: float
    delta: float
    te: float
    release_point: np.ndarray
    explode_point: np.ndarray
    # 每个导弹的单弹遮蔽掩码（离散）与时长（基于 DT）
    mask_by_missile: Dict[str, np.ndarray] = field(default_factory=dict)
    time_by_missile: Dict[str, float] = field(default_factory=dict)
    # 供 Stage-II 约束使用的“航迹配置 ID”（航向与速度）
    track_id: Tuple[float, float] = field(default=None)

    def score(self) -> Tuple[float, float]:
    
        if not self.time_by_missile:
            return (0.0, 0.0)
        vals = list(self.time_by_missile.values())
        return (min(vals), sum(vals))


def _single_cloud_mask_for_missile(
    M0: np.ndarray,
    vm: float,
    F0: np.ndarray,
    theta_rad: float,
    v: float,
    t_drop: float,
    t_fuse: float,
    t_grid: np.ndarray,
    points: np.ndarray = TARGET_POINTS,
    k_required: int = K_REQUIRED,
) -> np.ndarray:
    """返回布尔掩码：在各离散时刻是否满足 K-of-8 遮蔽。"""
    mask = np.zeros_like(t_grid, dtype=bool)
    t_boom = t_drop + t_fuse
    eff_start = t_boom
    eff_end = t_boom + CLOUD_LIFETIME
    # 只在有效期内判定
    idxs = np.where((t_grid >= eff_start) & (t_grid <= eff_end))[0]
    for idx in idxs:
        t = float(t_grid[idx])
        # 构造云团中心与导弹位置
        C = fx.cloud_center_at(F0, theta_rad, v, t_drop, t_fuse, t)
        M = fx.missile_pos(M0, vm, t)
        # K-of-8 判定
        count = 0
        for P in points:
            if fx.segment_point_min_dist(P, M, C) <= CLOUD_R:
                count += 1
                if count >= k_required:
                    mask[idx] = True
                    break
    return mask


def _gen_candidates_for_track(
    args,
) -> List[Candidate]:
    """子进程：固定一条 UAV 航迹 (theta_deg, v)，生成候选。"""
    (uav_name, F0_arr, theta_deg, v, t_grid_by_msl, params) = args
    F0 = np.array(F0_arr, dtype=float)
    theta_rad = math.radians(theta_deg)
    uf = heading_unit(theta_deg)

    results: List[Candidate] = []

    # 个性化离散参数（若缺省则回落到全局默认）
    heading_offsets = params.get("heading_offsets", HEADING_OFFSETS_DEG)
    alphas = params.get("alphas", ALPHAS)
    offset_radii = params.get("offset_radii", OFFSET_RADII)
    offset_angles = params.get("offset_angles", OFFSET_ANGLES_DEG)
    t_align_step = params.get("t_align_step", T_ALIGN_STEP)
    t_align_start = params.get("t_align_start", T_ALIGN_START)
    tmax_factor = params.get("tmax_factor", T_MAX_FACTOR)

    # 为每一枚导弹枚举对齐时刻与比例点
    for msl_name, (M0, t_grid) in t_grid_by_msl.items():
        # t_align 网格
        T_max = float(np.linalg.norm(M0 - O) / MISSILE_SPEED) * tmax_factor
        t_align_vals = np.arange(t_align_start, T_max + 1e-9, t_align_step)
        # 预计算导弹轨迹以便取 l(t)
        m_grid = missile_pos_grid(M0, MISSILE_SPEED, t_align_vals)
        # 逐个对齐
        for k, t_align in enumerate(t_align_vals):
            M_t = m_grid[k]
            dir_l = M_t - PT
            # 用 ALPHAS 取线段上点，并叠加横向小偏移
            for alpha in alphas:
                L = line_point(PT, M_t, float(alpha))
                for off in lateral_offsets_custom(dir_l, offset_radii, offset_angles):
                    L_off = L + off
                    # —— 反推 t_boom 与 Δ —— #
                    # 水平对准：C0_xy = F0_xy + v*uf_xy*t_boom ≈ L_off_xy + 3*(t_align - t_boom)*ez_xy (无)
                    # 因 sink 仅作用 z 方向，水平满足：F0_xy + v*uf_xy*t_boom = L_off_xy
                    t_boom = float(np.dot(L_off[:2] - F0[:2], uf[:2]) / (v + 1e-12))
                    if not (0.0 <= t_boom <= T_max + CLOUD_LIFETIME):
                        continue
                    # 竖直对准：F0_z - 1/2 g Δ^2 - 3*(t_align - t_boom) ≈ L_off_z
                    rhs = float(F0[2] - L_off[2] - CLOUD_SINK * (t_align - t_boom))
                    if rhs < 0:
                        continue
                    delta = math.sqrt(2.0 * rhs / (G + 1e-12))
                    tau = t_boom - delta
                    if tau < 0.0:
                        continue
                    # 组装候选并计算三枚导弹的掩码与时长
                    time_by_msl: Dict[str, float] = {}
                    mask_by_msl: Dict[str, np.ndarray] = {}
                    for name2, (M0_j, t_grid_j) in t_grid_by_msl.items():
                        mask = _single_cloud_mask_for_missile(
                            M0_j, MISSILE_SPEED, F0, theta_rad, v, tau, delta, t_grid_j,
                            points=TARGET_POINTS, k_required=K_REQUIRED
                        )
                        mask_by_msl[name2] = mask
                        time_by_msl[name2] = float(mask.sum() * (t_grid_j[1]-t_grid_j[0]))
                    if max(time_by_msl.values()) <= 0.0:
                        continue
                    release = fx.uav_pos(F0, theta_rad, v, tau)
                    explode = fx.boom_center(F0, theta_rad, v, tau, delta)
                    cand = Candidate(
                        uav=uav_name, theta_deg=float(theta_deg), v=float(v),
                        tau=float(tau), delta=float(delta), te=float(t_boom),
                        release_point=release, explode_point=explode,
                        mask_by_missile=mask_by_msl, time_by_missile=time_by_msl,
                        track_id=(round(theta_deg, 3), round(v, 3)),
                    )
                    results.append(cand)
    return results


# 阶段 I 候选

def generate_candidates_for_uav(uav_name: str, F0: np.ndarray,
                                t_grid_by_msl: Dict[str, Tuple[np.ndarray, np.ndarray]],
                                top_k: int = TOP_K_PER_UAV) -> List[Candidate]:
    """对一架 UAV：枚举一组 (θ, v)，并生成 Top-K 候选。"""
    params = get_personalized_params(uav_name, F0)
    theta0 = angle_to_target_deg(F0)
    headings = [theta0 + d for d in params["heading_offsets"]]
    speeds = list(params["speeds"])

    tasks = []
    for th in headings:
        for v in speeds:
            tasks.append((uav_name, F0, float(th), float(v), t_grid_by_msl, params))

    results_all: List[Candidate] = []
    start_ts = time.time()
    if USE_PARALLEL:
        ex, mode = _make_executor(PARALLEL_BACKEND, MAX_WORKERS)
        with ex:
            futures = [ex.submit(_gen_candidates_for_track, t) for t in tasks]
            total = len(futures)
            done = 0
            for fu in as_completed(futures):
                try:
                    results_all.extend(fu.result())
                except Exception as e:
                    print(f"[警告] 轨迹生成异常: {e}")
                done += 1
                if done % 5 == 0 or done == total:
                    elapsed = time.time() - start_ts
                    print(f"  {uav_name} 轨迹 {done}/{total}，候选={len(results_all)}  ({elapsed:.1f}s)")
    else:
        for t in tasks:
            results_all.extend(_gen_candidates_for_track(t))

    if len(results_all) == 0:
        return []

    # 依据阶段 I 评分排序取 Top-K
    results_all.sort(key=lambda c: stage1_score(c), reverse=True)
    return results_all[:top_k]


# 每 UAV 并行 Top-K
import heapq
from typing import Tuple

def _gen_candidates_for_uav_worker(args) -> Tuple[str, List['Candidate']]:
    """单进程完成一架 UAV 的全部 (θ,v) 网格搜索，只返回该机 Top-K 候选。
    这样可将全局并行任务数从 (5架×7×8=280) 缩减为 5，大幅降低多进程开销。
    """
    (uav_name, F0, t_grid_by_msl, top_k) = args
    params = get_personalized_params(uav_name, F0)
    theta0 = angle_to_target_deg(F0)
    headings = [theta0 + d for d in params["heading_offsets"]]
    speeds = list(params["speeds"])

    total_tracks = len(headings) * len(speeds)
    start_ts = time.time()
    vprint(f"[{uav_name}] 开始生成候选：{total_tracks} 条(θ,v)轨迹…", level=1)

    # 小顶堆维护 Top-K
    heap: List[Tuple[Tuple[float, float], int, Candidate]] = []
    push = heapq.heappush
    rep = heapq.heapreplace
    seq = 0  # 防止 key 相等时比较 Candidate 对象

    done_tracks = 0
    total_cands = 0
    best_seen: Tuple[float, float] = (0.0, 0.0)

    for th in headings:
        for v in speeds:
            cands = _gen_candidates_for_track((uav_name, F0, float(th), float(v), t_grid_by_msl, params))
            total_cands += len(cands)
            for c in cands:
                key = stage1_score(c)  # (0.0, sum_T) 或 (min_T, sum_T)
                seq += 1
                if len(heap) < top_k:
                    push(heap, (key, seq, c))
                else:
                    if key > heap[0][0]:
                        rep(heap, (key, seq, c))
                if key > best_seen:
                    best_seen = key
            done_tracks += 1
            if PROGRESS_VERBOSE >= 2 and (done_tracks % PROGRESS_EVERY_TRACK == 0 or done_tracks == total_tracks):
                elapsed = time.time() - start_ts
                vprint(
                    f"  [{uav_name}] 轨迹 {done_tracks}/{total_tracks}，累计候选={total_cands}，堆中TopK={len(heap)}，best(min,sum)={best_seen}，{elapsed:.1f}s",
                    level=2,
                )

    # 取出并按阶段 I 分数降序
    top = [c for _, _, c in heap]
    top.sort(key=lambda x: stage1_score(x), reverse=True)
    elapsed = time.time() - start_ts
    vprint(f"[{uav_name}] 完成：Top-K={len(top)}，best={stage1_score(top[0]) if top else (0.0,0.0)}，总候选={total_cands}，耗时 {elapsed:.1f}s", level=1)
    return (uav_name, top)


def generate_candidates_all(
    fy_init: Dict[str, np.ndarray],
    t_grid_by_msl: Dict[str, Tuple[np.ndarray, np.ndarray]],
    top_k: int = TOP_K_PER_UAV,
) -> Dict[str, List[Candidate]]:
    """并行层级：每架 UAV 再细分为若干分片，使总并发≈ 无人机数 × 分片数。"""
    # 组装任务（微批：每个 (θ,v) 作为一个独立任务，便于动态负载均衡）
    tasks = []
    meta: Dict[str, int] = {}
    for uav_name, F0 in fy_init.items():
        params = get_personalized_params(uav_name, F0)
        theta0 = angle_to_target_deg(F0)
        tracks = _grid_tracks_for_uav(theta0, params["heading_offsets"], params["speeds"])
        # 将(θ,v)按组打包，减少调度/回传开销
        if SHARD_SIZE and SHARD_SIZE > 1:
            chunks: List[List[Tuple[float, float]]] = [tracks[i:i+SHARD_SIZE] for i in range(0, len(tracks), SHARD_SIZE)]
        else:
            chunks = [[t] for t in tracks]
        meta[uav_name] = len(chunks)
        for idx, shard_tracks in enumerate(chunks):
            tasks.append((uav_name, F0, t_grid_by_msl, top_k, shard_tracks, idx, len(chunks), params))

    results_by: Dict[str, List[Candidate]] = {u: [] for u in fy_init}

    # 并行执行并合并分片结果
    if USE_PARALLEL and len(tasks) > 0:
        ex, mode = _make_executor(PARALLEL_BACKEND, MAX_WORKERS)
        with ex:
            futures = [ex.submit(_gen_candidates_for_uav_shard, t) for t in tasks]
            with tqdm(total=len(futures), desc=f"生成候选（微批：每轨迹1任务）") as bar:
                for fu in as_completed(futures):
                    try:
                        uav_name, shard_idx, top_list = fu.result()
                        results_by[uav_name].extend(top_list)
                        vprint(f"[完成] {uav_name}/分片{shard_idx+1}/{meta[uav_name]}: Top-K={len(top_list)}", level=1)
                    except Exception as e:
                        print(f"[WARN] UAV 分片生成异常: {e}")
                    finally:
                        bar.update(1)
    else:
        for t in tqdm(tasks, desc="生成候选（串行，微批每轨迹1任务）"):
            uav_name, shard_idx, top_list = _gen_candidates_for_uav_shard(t)
            results_by[uav_name].extend(top_list)
            vprint(f"[完成] {uav_name}/分片{shard_idx+1}/{meta[uav_name]}: Top-K={len(top_list)}", level=1)

    # 各 UAV 内合并并截断 Top-K（阶段 I 评分）
    for u, lst in results_by.items():
        lst.sort(key=lambda c: stage1_score(c), reverse=True)
        results_by[u] = lst[:top_k]
        best = stage1_score(results_by[u][0]) if results_by[u] else (0.0, 0.0)
        print(f"  {u}: 候选数={len(results_by[u])}，best(min_T, sum_T)={best}")

    return results_by


# 阶段 II 选择

def greedy_select(
    cands_by_uav: Dict[str, List[Candidate]],
    t_grid_by_msl: Dict[str, Tuple[np.ndarray, np.ndarray]],
    objective: str = OBJECTIVE,
    progress: bool = False,
    force_three_per_uav: bool = FORCE_THREE_PER_UAV,
) -> List[Candidate]:
    """在约束下从候选中贪心选择。

    约束：每 UAV ≤3；同一 UAV 仅能选同一 track_id；投放时刻彼此 ≥1s。
    目标：objective='maxmin' 或 'sum'。
    若 force_three_per_uav=True，则尽量让**每台无人机选满 3 枚**（若不可行则尽量多）。
    """
    selected: List[Candidate] = []

    selected_track: Dict[str, Tuple[float, float] | None] = {k: None for k in cands_by_uav}
    selected_taus: Dict[str, List[float]] = {k: [] for k in cands_by_uav}

    union_mask: Dict[str, np.ndarray] = {}
    for name, (M0, t_grid) in t_grid_by_msl.items():
        union_mask[name] = np.zeros_like(t_grid, dtype=bool)

    dt_map: Dict[str, float] = {}
    for name, (M0, tgrid) in t_grid_by_msl.items():
        if len(tgrid) >= 2:
            dt_map[name] = float(tgrid[1] - tgrid[0])
        else:
            dt_map[name] = DT

    pool: List[Candidate] = []
    for u, lst in cands_by_uav.items():
        pool.extend(lst)

    def feasible(c: Candidate) -> bool:
        if len([x for x in selected if x.uav == c.uav]) >= 3:
            return False
        tr = selected_track[c.uav]
        if (tr is not None) and (tr != c.track_id):
            return False
        for t0 in selected_taus[c.uav]:
            if abs(c.tau - t0) < 1.0 - 1e-9:
                return False
        return True

    target_total = 3 * len(cands_by_uav) if force_three_per_uav else 5 * 3
    pbar = tqdm(total=target_total, desc="组合选择") if progress else None

    while True:
        needers = set(
            u for u in cands_by_uav
            if len([x for x in selected if x.uav == u]) < 3
        ) if force_three_per_uav else set(cands_by_uav.keys())

        if force_three_per_uav and len(needers) == 0:
            break
        best_c = None
        best_key = (-1.0, -1.0)  # (min_gain, sum_gain)
        for c in pool:
            if force_three_per_uav and c.uav not in needers:
                continue
            if not feasible(c):
                continue
            gains = []
            for name, mask in c.mask_by_missile.items():
                base = union_mask[name]
                new = base | mask
                dt = float(t_grid_by_msl[name][1][1] - t_grid_by_msl[name][1][0])
                gain = float(new.sum() - base.sum()) * dt
                gains.append(gain)
            if objective == 'sum':
                key = (0.0, sum(gains))
                if key[1] <= 1e-12:
                    continue
            else:  # 'maxmin'
                key = (min(gains), sum(gains))
            if key > best_key:
                best_key = key
                best_c = c
        if best_c is None:
            break
        selected.append(best_c)
        if pbar is not None:
            pbar.update(1)
        if selected_track[best_c.uav] is None:
            selected_track[best_c.uav] = best_c.track_id
        selected_taus[best_c.uav].append(best_c.tau)
        for name in union_mask:
            union_mask[name] |= best_c.mask_by_missile[name]

        totals_now: Dict[str, float] = {}
        for name in union_mask:
            totals_now[name] = float(union_mask[name].sum()) * dt_map[name]

        num_u = len([x for x in selected if x.uav == best_c.uav])
        vprint(
            (
                f"  + 选中 {best_c.uav} | θ={best_c.theta_deg:.1f}° v={best_c.v:.1f} | "
                f"τ={best_c.tau:.2f}s Δ={best_c.delta:.2f}s | 当前该机 {num_u}/3 | "
                f"累计联合: M1={totals_now.get('M1',0):.2f}s, M2={totals_now.get('M2',0):.2f}s, M3={totals_now.get('M3',0):.2f}s"
            ),
            level=1,
        )
        if pbar is not None:
            pbar.set_postfix_str(
                " ".join([
                    f"M1={totals_now.get('M1',0):.2f}s",
                    f"M2={totals_now.get('M2',0):.2f}s",
                    f"M3={totals_now.get('M3',0):.2f}s",
                ])
            )
        new_pool = []
        for c in pool:
            if c.uav == best_c.uav:
                if c.track_id != best_c.track_id:
                    continue
                if any(abs(c.tau - t0) < 1.0 - 1e-9 for t0 in selected_taus[c.uav]):
                    continue
            new_pool.append(c)
        pool = new_pool
        for u in list(selected_taus.keys()):
            if len([x for x in selected if x.uav == u]) >= 3:
                pool = [c for c in pool if c.uav != u]
    if pbar is not None:
        pbar.close()
    return selected


# 精修区间

def refined_union_intervals_for_missile(
    cands: List[Candidate],
    M0: np.ndarray,
    vm: float,
    dt: float = REFINE_DT,
    eps: float = REFINE_EPS,
) -> List[Tuple[float, float]]:
    """复用共享的“不同航迹多弹并集”区间计算（K-of-N）。"""
    if not cands:
        return []
    can_list: List[dict] = []
    for c in cands:
        can_list.append({
            "F0": FY_INIT[c.uav],
            "theta": math.radians(c.theta_deg),
            "v": c.v,
            "t_drop": c.tau,
            "t_fuse": c.delta,
        })
    return fx.union_coverage_intervals_varied(
        M0, vm, can_list, dt=dt, eps=eps, R=CLOUD_R,
        points=TARGET_POINTS, k_required=K_REQUIRED,
    )


 # ---------------------------- 结果写出：按模板列对齐 ---------------------------- #

def _write_with_template(df_out: pd.DataFrame,
                         template_path: str = 'result3.xlsx',
                         out_path: str = 'result3_out.xlsx') -> None:
    """将 df_out 按模板 Excel 的列顺序写出：
    - 若 template_path 存在：读取其首行表头作为列模板；
      * 模板有而 df 无的列：补空字符串；
      * df 多出的列：丢弃。
    - 若模板不存在：直接按 df_out 原列写。
    写出优先 Excel，失败则回退 CSV（out_path 对应 .xlsx 与 .csv）。
    """
    try:
        import os
        tpl_cols = None
        if os.path.exists(template_path):
            try:
                tpl_header = pd.read_excel(template_path, nrows=0)
                tpl_cols = list(tpl_header.columns)
            except Exception as e:
                print('[提示] 模板读取失败，将按 df 原列写出。原因：', e)
        if tpl_cols is not None and len(tpl_cols) > 0:
            aligned = pd.DataFrame({c: (df_out[c] if c in df_out.columns else '') for c in tpl_cols})
        else:
            aligned = df_out.copy()
        # 写 Excel
        with pd.ExcelWriter(out_path, engine='openpyxl', mode='w') as writer:
            aligned.to_excel(writer, index=False)
        print(f'已按模板写出 {out_path} (模板: {template_path if tpl_cols else "无"})')
    except Exception as e:
        print('[提示] 写 Excel 失败，改写 CSV:', e)
        try:
            csv_path = (out_path[:-5] + '.csv') if out_path.lower().endswith('.xlsx') else (out_path + '.csv')
            aligned.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print('已写出结果到', csv_path)
        except Exception as e2:
            print('[错误] 写 CSV 也失败：', e2)


# 转模板行

def build_template_dataframe(chosen: List['Candidate']) -> pd.DataFrame:
    """把已选干扰弹列表展开成模板要求的逐弹逐导弹行。
    模板列：
      1. 无人机编号
      2. 无人机运动方向
      3. 无人机运动速度 (m/s)
      4. 烟幕干扰弹编号
      5. 烟幕干扰弹投放点的x坐标 (m)
      6. 烟幕干扰弹投放点的y坐标 (m)
      7. 烟幕干扰弹投放点的z坐标 (m)
      8. 烟幕干扰弹起爆点的x坐标 (m)
      9. 烟幕干扰弹起爆点的y坐标 (m)
     10. 烟幕干扰弹起爆点的z坐标 (m)
     11. 有效干扰时长 (s)
     12. 干扰的导弹编号
    """
    cols = [
        '无人机编号', '无人机运动方向', '无人机运动速度 (m/s)', '烟幕干扰弹编号',
        '烟幕干扰弹投放点的x坐标 (m)', '烟幕干扰弹投放点的y坐标 (m)', '烟幕干扰弹投放点的z坐标 (m)',
        '烟幕干扰弹起爆点的x坐标 (m)', '烟幕干扰弹起爆点的y坐标 (m)', '烟幕干扰弹起爆点的z坐标 (m)',
        '有效干扰时长 (s)', '干扰的导弹编号'
    ]
    if not chosen:
        return pd.DataFrame(columns=cols)

    # 先按每架无人机、按投放时刻排序，并给该机内的弹编号 1..N
    by_uav: Dict[str, List[Candidate]] = {u: [] for u in FY_INIT.keys()}
    for c in chosen:
        by_uav.setdefault(c.uav, []).append(c)
    rows = []
    for uav, lst in by_uav.items():
        lst.sort(key=lambda x: x.tau)
        for idx, c in enumerate(lst, start=1):
            for msl in ['M1', 'M2', 'M3']:
                dur = float(c.time_by_missile.get(msl, 0.0) or 0.0)
                if dur <= 0.0:
                    continue
                rows.append({
                    '无人机编号': c.uav,
                    '无人机运动方向': round(float(c.theta_deg), 3),
                    '无人机运动速度 (m/s)': round(float(c.v), 3),
                    '烟幕干扰弹编号': idx,
                    '烟幕干扰弹投放点的x坐标 (m)': round(float(c.release_point[0]), 3),
                    '烟幕干扰弹投放点的y坐标 (m)': round(float(c.release_point[1]), 3),
                    '烟幕干扰弹投放点的z坐标 (m)': round(float(c.release_point[2]), 3),
                    '烟幕干扰弹起爆点的x坐标 (m)': round(float(c.explode_point[0]), 3),
                    '烟幕干扰弹起爆点的y坐标 (m)': round(float(c.explode_point[1]), 3),
                    '烟幕干扰弹起爆点的z坐标 (m)': round(float(c.explode_point[2]), 3),
                    '有效干扰时长 (s)': round(dur, 6),
                    '干扰的导弹编号': msl,
                })
    df = pd.DataFrame(rows, columns=cols)
    return df

# 主流程

def solve_p5() -> None:
    # 为三枚导弹构建时间网格
    t_grid_by_msl: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, M0 in M_INIT.items():
        T_max = float(np.linalg.norm(M0 - O) / MISSILE_SPEED) * T_MAX_FACTOR
        t_grid = np.arange(0.0, T_max + 1e-9, DT)
        t_grid_by_msl[name] = (M0, t_grid)
    print(f"T_MAXs (global factor={T_MAX_FACTOR:.2f}; 每UAV可覆盖自定义 tmax_factor 用于对齐搜索)",
          {k: round(float(np.linalg.norm(v - O) / MISSILE_SPEED) * T_MAX_FACTOR, 2) for k, v in M_INIT.items()})

    # 运行签名（影响候选/选择结果的关键参数），用于缓存键
    sig = _run_signature()

    # ------- 阶段 I：候选（带缓存） -------
    print("\n[阶段I] 并行生成全部 UAV 候选…")
    cands_by = None
    if ENABLE_CACHE:
        cands_by = cache_load('cands_by', sig)
    if cands_by is None:
        cands_by = generate_candidates_all(FY_INIT, t_grid_by_msl, top_k=TOP_K_PER_UAV)
        if ENABLE_CACHE:
            cache_save('cands_by', sig, cands_by)

    # ------- 阶段 II：组合选择（带缓存） -------
    print("\n[阶段II] 组合选择（贪心）…")
    chosen = None
    if ENABLE_CACHE:
        chosen = cache_load('chosen', sig)
    if chosen is None:
        chosen = greedy_select(cands_by, t_grid_by_msl, objective=OBJECTIVE, progress=True)
        if ENABLE_CACHE:
            cache_save('chosen', sig, chosen)
    print(f"  已选干扰弹数量：{len(chosen)}")
    for u in FY_INIT:
        num = len([c for c in chosen if c.uav == u])
        if FORCE_THREE_PER_UAV:
            if num < 3:
                print(f"  [提示] {u} 仅选到 {num}/3（候选不足或受同轨迹/1s 约束限制）")
        else:
            if num == 0:
                print(f"  [提示] {u} 未选中（可能该机候选遮蔽效果较弱或受 1s 约束限制）")

    # 生成模板格式的明细行（逐弹 × 逐导弹）并写出
    df_tpl = build_template_dataframe(chosen)
    if ENABLE_CACHE:
        cache_save('df_tpl', sig, df_tpl)
    # 若仅想改导出格式/文件名，可直接：df_tpl = cache_load('df_tpl', sig) 然后重写出

    # 建议：不覆盖模板，输出到 result3_out.xlsx；如需覆盖可把 out_path 改为与 template_path 相同
    TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'result3.xlsx')  # 如果你还需要这个模板的话，需要确认它的位置
    OUTPUT_PATH = os.path.join(RUN_DIR, 'result3_out.xlsx')
    _write_with_template(df_tpl, template_path=TEMPLATE_PATH, out_path=OUTPUT_PATH)

    # ------- 终端汇总（总时长/区间段数）：恢复原有统计输出 -------
    intervals_by: Dict[str, List[Tuple[float, float]]] = {}
    totals_by: Dict[str, float] = {}
    time_sum = 0.0
    tmax_by: Dict[str, float] = {}
    for name, M0 in M_INIT.items():
        ints = refined_union_intervals_for_missile(chosen, M0, MISSILE_SPEED, dt=REFINE_DT, eps=REFINE_EPS)
        intervals_by[name] = ints
        total = float(sum(max(0.0, b - a) for a, b in ints))
        totals_by[name] = total
        time_sum += total
        tmax_by[name] = float(np.linalg.norm(M0 - O) / MISSILE_SPEED) * T_MAX_FACTOR
        print(f"  {name}: total_union_time = {total:.6f}s, intervals={len(ints)} 段")
    print(f"三枚导弹总时间：{time_sum:.6f}s；最短={min(totals_by.values()) if totals_by else 0.0:.6f}s")

    # 可视化：导出导弹时间轴条形图
    try:
        plot_missile_timeline(intervals_by, tmax_by, out_png=os.path.join(RUN_DIR, 'missile_coverage_timeline.png'))
        print(f"已输出导弹遮蔽时间轴图：{os.path.join(RUN_DIR, 'missile_coverage_timeline.png')}")
    except Exception as e:
        print(f"[提示] 生成导弹时间轴图失败：{e}")



if __name__ == '__main__':
    solve_p5()
