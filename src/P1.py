from functions import p1_defaults, evaluate_strategy

if __name__ == "__main__":
    cfg = p1_defaults()
    result = evaluate_strategy(
        cfg["M0"], cfg["F0"], cfg["theta"], cfg["v"], cfg["t_drop"], cfg["t_fuse"],
        vm=cfg["vm"], dt=0.01, eps=1e-6, k_required=8, points=cfg["points"],
    )

    intervals = result["intervals"]
    total = result["total_time"]
    if not intervals:
        print("未出现有效遮蔽区间")
    else:
        for idx, (a, b) in enumerate(intervals, 1):
            print(f"区间{idx}: 开始 {a:.6f}s  结束 {b:.6f}s  时长 {b-a:.6f}s")
        print(f"有效遮蔽总时长为：{total:.6f} 秒")
