"""中央金属物体与背景高斯点发射率抽检脚本（纯 CPU，可直接验收服务器训练结果）。

针对类似 docs/trunk_bg 的完整训练产物目录，自动检查：
1. 背景是否完整保留（对比 stage1/stage2 的 PSNR、cfg_args 中 apply_fg_mask）；
2. 逐点先验统计（object_prob / metal_prob 覆盖比例与分布）；
3. 阶段二各迭代 checkpoint（如 35000 -> 50000）的分区发射率演化趋势；
4. 抽取中央金属物体核心区（高 object_prob + 高 opacity + 靠近物体质心）与背景区代表性高斯点，
   逐点打印 xyz、opacity、object_prob、metal_prob、base_color、roughness、rho、emissivity。

用法：
  python script/inspect_object_emissivity.py --work_dir docs/trunk_bg
  python script/inspect_object_emissivity.py --work_dir docs/trunk_bg --num_samples 15
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.analyze_emissivity import (
    _safe_torch_load_cpu,
    compute_auc_diel_gt_metal,
    compute_emissivity,
    compute_hist_overlap,
    load_pbr_params_from_ckpt,
)


def find_stage2_ckpts(stage2_dir):
    paths = glob.glob(os.path.join(stage2_dir, "chkpnt*.pth"))
    items = []
    for p in paths:
        m = re.search(r"chkpnt(\d+)\.pth$", os.path.basename(p))
        if m:
            items.append((int(m.group(1)), p))
    return sorted(items, key=lambda x: x[0])


def pct_in_range(arr, lo, hi):
    if arr.size == 0:
        return 0.0
    return float(((arr >= lo) & (arr <= hi)).mean())


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="抽检中央金属物体与背景高斯点的发射率与改动验收")
    parser.add_argument("--work_dir", type=str, required=True, help="训练产物目录（含 stage1/ stage2/ material_prior/）")
    parser.add_argument("--num_samples", type=int, default=12, help="中央物体与背景各自抽检打印的高斯点数")
    parser.add_argument("--core_obj_thresh", type=float, default=0.90, help="中央物体核心区 object_prob 阈值")
    parser.add_argument("--min_opacity", type=float, default=0.50, help="抽检表面点时的最小不透明度")
    parser.add_argument("--base_color_upper", type=float, default=0.95)
    args = parser.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    stage1_dir = os.path.join(work_dir, "stage1")
    stage2_dir = os.path.join(work_dir, "stage2")
    prior_dir = os.path.join(work_dir, "material_prior")

    print("=" * 72)
    print(f"训练产物验收报告: {work_dir}")
    print("=" * 72)

    # 1. 背景保留与训练 PSNR 对比
    for label, d in (("Stage1", stage1_dir), ("Stage2", stage2_dir)):
        cfg_p = os.path.join(d, "cfg_args")
        loss_p = os.path.join(d, "train_loss.txt")
        if os.path.isfile(cfg_p):
            cfg_txt = open(cfg_p, encoding="utf-8", errors="replace").read().strip()
            has_flag = "apply_fg_mask=False" in cfg_txt
            print(f"[{label} cfg_args] apply_fg_mask=False: {has_flag}")
        if os.path.isfile(loss_p):
            print(f"[{label} train_loss] {open(loss_p, encoding='utf-8', errors='replace').read().strip()}")

    # 2. 先验信息
    stats_p = os.path.join(prior_dir, "metal_prior_stats.json")
    if os.path.isfile(stats_p):
        meta = json.load(open(stats_p, encoding="utf-8"))
        print(
            f"[Prior stats] N={meta.get('num_gaussians')}, m_obj={meta.get('metallic')} "
            f"(source={meta.get('metallic_source')}), obj_ratio(>0.5)={meta.get('object_ratio_at_thresh', 0):.2%}, "
            f"erode={meta.get('erode')}"
        )

    obj_prob = np.load(os.path.join(prior_dir, "object_prob.npy")).reshape(-1).astype(np.float32)
    met_prob = np.load(os.path.join(prior_dir, "metal_prob.npy")).reshape(-1).astype(np.float32)
    N = obj_prob.shape[0]
    print(
        f"[Prob dist]   object_prob in [{obj_prob.min():.4f}, {obj_prob.max():.4f}] "
        f"(>=0.5: {(obj_prob>=0.5).sum()}/{N}={((obj_prob>=0.5).mean()):.1%}, "
        f">={args.core_obj_thresh:.2f}: {(obj_prob>=args.core_obj_thresh).sum()}); "
        f"metal_prob in [{met_prob.min():.4f}, {met_prob.max():.4f}]"
    )

    # 3. 各阶段二 checkpoint 的发射率演化
    ckpts = find_stage2_ckpts(stage2_dir)
    if not ckpts:
        raise FileNotFoundError(f"未在 {stage2_dir} 找到 chkpnt*.pth")

    print("\n--- 阶段二迭代过程分区发射率演化（LUT 模式） ---")
    last_data = None
    for it, ckpt_path in ckpts:
        bc, rough, op = load_pbr_params_from_ckpt(ckpt_path, base_color_upper=args.base_color_upper)
        eps, rho = compute_emissivity(bc, rough, torch.from_numpy(met_prob), mode="lut")
        op_np = op.reshape(-1).numpy()
        bc_np = bc.mean(dim=-1).numpy()
        r_np = rough.reshape(-1).numpy()

        is_core = (obj_prob >= args.core_obj_thresh) & (op_np >= args.min_opacity)
        is_obj = (obj_prob >= 0.5) & (op_np >= args.min_opacity)
        is_bg = (obj_prob <= 0.05) & (op_np >= args.min_opacity)

        auc = compute_auc_diel_gt_metal(eps[is_core], eps[is_bg])
        ovl = compute_hist_overlap(eps[is_core], eps[is_bg])

        print(f"\n[Iter {it}]")
        for tag, mask, lo, hi in (
            (f"中央物体核心 (obj>={args.core_obj_thresh:.2f}, op>={args.min_opacity})", is_core, 0.05, 0.65),
            (f"中央物体整体 (obj>=0.50, op>={args.min_opacity})", is_obj, 0.05, 0.65),
            (f"背景介电表面 (obj<=0.05, op>={args.min_opacity})", is_bg, 0.65, 0.98),
        ):
            e = eps[mask]
            if e.size == 0:
                print(f"  {tag}: 0 pts")
                continue
            print(
                f"  {tag} (n={e.size:5d}): "
                f"ε={e.mean():.4f}±{e.std():.4f} (中位 {np.median(e):.4f}, P5={np.percentile(e,5):.3f}, P95={np.percentile(e,95):.3f}) | "
                f"落在[{lo:.2f},{hi:.2f}]比例={pct_in_range(e, lo, hi):.1%} | "
                f"bc={bc_np[mask].mean():.3f}, rough={r_np[mask].mean():.3f}"
            )
        print(f"  分离度 (背景 vs 核心物体): ROC-AUC={auc:.4f}, OVL={ovl:.4f}")
        last_data = (it, ckpt_path, bc, rough, op, eps, rho)

    # 4. 核对自带 eps_stats.npz（如果存在）与最终 ckpt 是否一致
    eps_npz_p = os.path.join(prior_dir, "eps_stats.npz")
    final_it, final_ckpt, bc, rough, op, eps, rho = last_data
    if os.path.isfile(eps_npz_p):
        npz = np.load(eps_npz_p)
        if "eps" in npz.files and npz["eps"].shape == eps.shape:
            diff = np.abs(npz["eps"] - eps).max()
            print(f"\n[校验] material_prior/eps_stats.npz 与 chkpnt{final_it} 离线重算最大差值: {diff:.6f}")

    # 5. 抽检最终 checkpoint 中央物体质心附近高斯点 vs 背景高斯点
    payload = _safe_torch_load_cpu(final_ckpt)
    xyz = payload[0][1].detach().float().numpy()
    op_np = op.reshape(-1).numpy()
    bc_np = bc.mean(dim=-1).numpy()
    r_np = rough.reshape(-1).numpy()

    core_idx = np.flatnonzero((obj_prob >= max(args.core_obj_thresh, 0.95)) & (op_np >= max(args.min_opacity, 0.8)))
    if core_idx.size < args.num_samples:
        core_idx = np.flatnonzero((obj_prob >= args.core_obj_thresh) & (op_np >= args.min_opacity))

    centroid = np.median(xyz[core_idx], axis=0)
    dists = np.linalg.norm(xyz[core_idx] - centroid, axis=1)
    order = np.argsort(dists)

    print(f"\n--- 最终权重 (Iter {final_it}) 中央物体质心附近抽检点（质心 {centroid.round(3)}） ---")
    print(f"{'idx':>6} | {'xyz':>25} | {'dist':>6} | {'op':>5} | {'obj_p':>5} | {'met_p':>5} | {'bc':>6} | {'rough':>5} | {'rho':>6} | {'eps':>6}")
    for k in order[: args.num_samples]:
        i = core_idx[k]
        print(
            f"{i:6d} | ({xyz[i,0]:7.3f},{xyz[i,1]:7.3f},{xyz[i,2]:7.3f}) | {dists[k]:6.3f} | "
            f"{op_np[i]:5.3f} | {obj_prob[i]:5.3f} | {met_prob[i]:5.3f} | "
            f"{bc_np[i]:6.4f} | {r_np[i]:5.3f} | {rho[i]:6.4f} | {eps[i]:6.4f}"
        )

    # 额外抽检：中央物体核心区按 ε 分位数均匀抽 5 个点（看分布全貌，避免只看质心有偏差）
    core_eps = eps[core_idx]
    q_order = np.argsort(core_eps)
    print(f"\n--- 中央物体核心区按 ε 分位数抽检（P10 / P25 / P50 / P75 / P90） ---")
    for q in (0.10, 0.25, 0.50, 0.75, 0.90):
        pos = min(int(q * len(q_order)), len(q_order) - 1)
        i = core_idx[q_order[pos]]
        print(
            f"  P{int(q*100):02d} idx={i:6d} | op={op_np[i]:.3f} | obj_p={obj_prob[i]:.3f} | "
            f"met_p={met_prob[i]:.3f} | bc={bc_np[i]:.4f} | rough={r_np[i]:.3f} | rho={rho[i]:.4f} | eps={eps[i]:.4f}"
        )

    bg_idx = np.flatnonzero((obj_prob <= 0.01) & (op_np >= max(args.min_opacity, 0.8)))
    if bg_idx.size > 0:
        rng = np.random.default_rng(42)
        bg_pick = rng.choice(bg_idx, size=min(args.num_samples, bg_idx.size), replace=False)
        print(f"\n--- 最终权重 (Iter {final_it}) 背景表面对照抽检点（obj_prob<=0.01, op>=0.8） ---")
        print(f"{'idx':>6} | {'xyz':>25} | {'op':>5} | {'obj_p':>5} | {'met_p':>5} | {'bc':>6} | {'rough':>5} | {'rho':>6} | {'eps':>6}")
        for i in bg_pick:
            print(
                f"{i:6d} | ({xyz[i,0]:7.3f},{xyz[i,1]:7.3f},{xyz[i,2]:7.3f}) | "
                f"{op_np[i]:5.3f} | {obj_prob[i]:5.3f} | {met_prob[i]:5.3f} | "
                f"{bc_np[i]:6.4f} | {r_np[i]:5.3f} | {rho[i]:6.4f} | {eps[i]:6.4f}"
            )


if __name__ == "__main__":
    main()
