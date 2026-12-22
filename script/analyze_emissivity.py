"""P2: 中波红外逐点发射率（ε）离线统计、误差计算与分布直方图工具（纯 CPU 可运行）。

无需 CUDA 扩展（bvh / r3dg_rasterization / simple_knn），可在本地笔记本或服务器直接运行！
严格复现 gaussian_renderer/neilf.py 的 Karis LUT 与 analytic 公式，计算每个高斯点的：
  - base_color（激活后 [0.03, 0.95]）
  - roughness（激活后 [0.09, 0.99]）
  - 半球反射率 ρ 与基尔霍夫发射率 ε = 1 - ρ

输出：
  1. 分区统计（全场景 / 金属物体区 / 非金属背景区）：均值、标准差、中位数、P5/P95；
  2. 金属区与介电区 ε 分离度指标：ROC-AUC（介电 ε > 金属 ε）与直方图重叠系数 OVL；
  3. 仿真真值误差（传入 --gt_eps 时）：MAE |ε - ε_GT|、RMSE、偏差 Bias；
  4. JSON + Markdown 论文表格 + 直方图 CSV；若环境装有 matplotlib 则自动保存高清分布图 PNG
     （支持 --compare_ckpt 将无先验 λ=0 与完整方法画在同一张对比图上！）。

示例：
  # 1. 真实混合场景分区统计 + 直方图
  python script/analyze_emissivity.py \\
      --checkpoint output/scene/neilf/chkpnt30000.pth \\
      --material_prob_path scene/material_prior/metal_prob.npy \\
      --out_dir output/scene/emissivity_analysis

  # 2. 对比 λ_prior=0（无先验）与完整方法（直接出第 4 章图 4-1）
  python script/analyze_emissivity.py \\
      --checkpoint output/scene/neilf_full/chkpnt30000.pth \\
      --compare_ckpt output/scene/neilf_noprior/chkpnt30000.pth \\
      --material_prob_path scene/material_prior/metal_prob.npy \\
      --out_dir output/scene/emissivity_compare

  # 3. SRBRDF 仿真场景反演误差（已知 ε_GT = 0.85，直接出第 5 章表 5-3）
  python script/analyze_emissivity.py \\
      --checkpoint output/sim_monkey/neilf/chkpnt30000.pth \\
      --gt_eps 0.85 --out_dir output/sim_monkey/emissivity_gt
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LUT_PATH = ROOT / "computebrdf" / "spec_lut.npz"


def _safe_torch_load_cpu(ckpt_path):
    """兼容 PyTorch <2.6 与 >=2.6（默认 weights_only=True 会拒载含 numpy scalar 的旧 ckpt）。"""
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def load_pbr_params_from_ckpt(ckpt_path, base_color_upper=0.95):
    """纯 CPU 从 chkpnt*.pth 读取激活后的 base_color [N,3]、roughness [N,1]、opacity [N,1]。"""
    payload = _safe_torch_load_cpu(ckpt_path)
    model_args = payload[0] if isinstance(payload, (tuple, list)) and len(payload) == 2 and isinstance(payload[0], (list, tuple)) else payload
    if len(model_args) <= 16:
        raise ValueError(
            f"{ckpt_path} 中不包含 PBR 属性（len={len(model_args)}），请确认传入的是阶段二 neilf 的 checkpoint。"
        )
    raw_opacity = model_args[7].detach().float()
    raw_base_color = model_args[15].detach().float()
    raw_roughness = model_args[16].detach().float()

    # 与 scene/gaussian_model.py:45-52 严格一致
    scale_bc = float(base_color_upper) - 0.03
    opacity = torch.sigmoid(raw_opacity)
    base_color = torch.sigmoid(raw_base_color) * scale_bc + 0.03
    roughness = torch.sigmoid(raw_roughness) * 0.9 + 0.09
    return base_color, roughness, opacity


def lookup_spec_ab_cpu(roughness, ndv, lut_path=DEFAULT_LUT_PATH):
    """与 gaussian_renderer/neilf.py:lookup_spec_ab 逐位一致的双线性 Karis LUT 查询。"""
    data = np.load(str(lut_path))
    A = torch.as_tensor(data["A"], dtype=torch.float32)
    B = torch.as_tensor(data["B"], dtype=torch.float32)
    r_ax = torch.as_tensor(data["roughness"], dtype=torch.float32)
    v_ax = torch.as_tensor(data["ndv"], dtype=torch.float32)

    shape = roughness.shape
    r = roughness.reshape(-1).clamp(r_ax[0], r_ax[-1])
    v = ndv.reshape(-1).clamp(v_ax[0], v_ax[-1])
    iv = (torch.searchsorted(r_ax, r, right=True) - 1).clamp_(0, r_ax.numel() - 2)
    iu = (torch.searchsorted(v_ax, v, right=True) - 1).clamp_(0, v_ax.numel() - 2)
    fr = ((r - r_ax[iv]) / (r_ax[iv + 1] - r_ax[iv])).clamp_(0, 1)
    fv = ((v - v_ax[iu]) / (v_ax[iu + 1] - v_ax[iu])).clamp_(0, 1)

    out = []
    for M in (A, B):
        m = (
            M[iu, iv] * (1 - fv) * (1 - fr)
            + M[iu, iv + 1] * (1 - fv) * fr
            + M[iu + 1, iv] * fv * (1 - fr)
            + M[iu + 1, iv + 1] * fv * fr
        )
        out.append(m.view(shape))
    return out


def compute_emissivity(base_color, roughness, metallic, mode="lut", lut_path=DEFAULT_LUT_PATH):
    """计算逐点发射率 ε [N] 与半球反射率 ρ [N]，与 neilf.py:487-495 完全一致。"""
    m = metallic.reshape(-1, 1).float()
    f0 = 0.04 * (1.0 - m) + base_color * m
    if mode == "lut":
        A, B = lookup_spec_ab_cpu(roughness, torch.ones_like(roughness), lut_path=lut_path)
        rho_rgb = (base_color * (1.0 - m) + f0 * A + B).clamp(0.0, 1.0)
    elif mode == "analytic":
        rho_rgb = (base_color + 0.04 * (1.0 - m)).clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    eps_rgb = 1.0 - rho_rgb
    return eps_rgb.mean(dim=-1).numpy(), rho_rgb.mean(dim=-1).numpy()


def compute_auc_diel_gt_metal(eps_metal, eps_diel, max_samples=50000):
    """纯 numpy 计算 ROC-AUC = P(ε_diel > ε_metal)，衡量两类材质发射率可分性（越接近 1 越好）。"""
    if eps_metal.size == 0 or eps_diel.size == 0:
        return None
    rng = np.random.default_rng(0)
    a = eps_diel if eps_diel.size <= max_samples else rng.choice(eps_diel, max_samples, replace=False)
    b = eps_metal if eps_metal.size <= max_samples else rng.choice(eps_metal, max_samples, replace=False)
    combined = np.concatenate([a, b])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, combined.size + 1, dtype=np.float64)
    # 处理相等值的平均秩
    sorted_vals = combined[order]
    diffs = np.flatnonzero(np.diff(sorted_vals))
    starts = np.r_[0, diffs + 1]
    ends = np.r_[diffs + 1, sorted_vals.size]
    for s, e in zip(starts, ends):
        if e - s > 1:
            avg_rank = 0.5 * (s + 1 + e)
            ranks[order[s:e]] = avg_rank
    rank_sum_a = ranks[: a.size].sum()
    u = rank_sum_a - a.size * (a.size + 1) / 2.0
    return float(u / (a.size * b.size))


def compute_hist_overlap(eps_metal, eps_diel, bins=50):
    """直方图重叠系数 OVL ∈ [0, 1]（越小说明金属与介电分布分离越清晰）。"""
    if eps_metal.size == 0 or eps_diel.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    h1, _ = np.histogram(eps_metal, bins=edges)
    h2, _ = np.histogram(eps_diel, bins=edges)
    p1 = h1 / max(h1.sum(), 1)
    p2 = h2 / max(h2.sum(), 1)
    return float(np.minimum(p1, p2).sum())


def region_stats(arr):
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def gt_error_stats(eps, gt_eps):
    if eps.size == 0:
        return None
    diff = eps - float(gt_eps)
    return {
        "gt_eps": float(gt_eps),
        "mae": float(np.abs(diff).mean()),
        "rmse": float(math.sqrt(float((diff ** 2).mean()))),
        "bias": float(diff.mean()),
    }


def analyze_one(
    ckpt_path,
    material_prob_path="",
    object_prob_path="",
    metallic_scalar=0.0,
    mode="lut",
    metal_thresh=0.5,
    min_opacity=0.0,
    base_color_upper=0.95,
    gt_eps=None,
    lut_path=DEFAULT_LUT_PATH,
):
    base_color, roughness, opacity = load_pbr_params_from_ckpt(ckpt_path, base_color_upper=base_color_upper)
    N = base_color.shape[0]
    if material_prob_path:
        mp = np.load(material_prob_path).reshape(-1).astype(np.float32)
        if mp.shape[0] != N:
            raise ValueError(f"metal_prob 长度 ({mp.shape[0]}) 与高斯点数 ({N}) 不一致")
        metallic = torch.from_numpy(mp)
    else:
        metallic = torch.full((N,), float(metallic_scalar), dtype=torch.float32)

    if object_prob_path:
        oprob = np.load(object_prob_path).reshape(-1).astype(np.float32)
        if oprob.shape[0] != N:
            raise ValueError(f"object_prob 长度 ({oprob.shape[0]}) 与高斯点数 ({N}) 不一致")
    else:
        oprob = None

    eps, rho = compute_emissivity(base_color, roughness, metallic, mode=mode, lut_path=lut_path)
    bc_mean = base_color.mean(dim=-1).numpy()
    r_np = roughness.reshape(-1).numpy()
    op_np = opacity.reshape(-1).numpy()
    m_np = metallic.numpy()

    keep = op_np >= float(min_opacity)
    eps_k, rho_k, bc_k, r_k, m_k = eps[keep], rho[keep], bc_mean[keep], r_np[keep], m_np[keep]
    if oprob is not None:
        is_metal = oprob[keep] >= float(metal_thresh)
    else:
        is_metal = m_k >= float(metal_thresh)
    is_diel = ~is_metal

    result = {
        "checkpoint": str(ckpt_path),
        "mode": mode,
        "base_color_upper": base_color_upper,
        "min_opacity": min_opacity,
        "metal_thresh": metal_thresh,
        "num_total": int(N),
        "num_kept": int(keep.sum()),
        "all": {
            "emissivity": region_stats(eps_k),
            "reflectance": region_stats(rho_k),
            "base_color": region_stats(bc_k),
            "roughness": region_stats(r_k),
        },
        "metal": {
            "emissivity": region_stats(eps_k[is_metal]),
            "base_color": region_stats(bc_k[is_metal]),
            "roughness": region_stats(r_k[is_metal]),
        },
        "dielectric_bg": {
            "emissivity": region_stats(eps_k[is_diel]),
            "base_color": region_stats(bc_k[is_diel]),
            "roughness": region_stats(r_k[is_diel]),
        },
        "separability": {
            "roc_auc_diel_gt_metal": compute_auc_diel_gt_metal(eps_k[is_metal], eps_k[is_diel]),
            "hist_overlap_ovl": compute_hist_overlap(eps_k[is_metal], eps_k[is_diel]),
        },
    }

    if gt_eps is not None:
        result["gt_error_all"] = gt_error_stats(eps_k, gt_eps)
        if is_metal.sum() > 0:
            result["gt_error_metal"] = gt_error_stats(eps_k[is_metal], gt_eps)

    raw_arrays = {
        "eps_all": eps_k,
        "eps_metal": eps_k[is_metal],
        "eps_diel": eps_k[is_diel],
    }
    return result, raw_arrays


def save_hist_csv(out_path, raw_arrays, bins=50):
    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h_all, _ = np.histogram(raw_arrays["eps_all"], bins=edges)
    h_met, _ = np.histogram(raw_arrays["eps_metal"], bins=edges)
    h_diel, _ = np.histogram(raw_arrays["eps_diel"], bins=edges)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("bin_center,count_all,count_metal,count_dielectric\n")
        for c, a, m, d in zip(centers, h_all, h_met, h_diel):
            f.write(f"{c:.4f},{int(a)},{int(m)},{int(d)}\n")


def try_plot_histograms(out_png, primary_raw, compare_raw=None, gt_eps=None,
                        primary_label="Full Method", compare_label="No Prior (λ=0)"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[INFO] matplotlib 不可用（{e}），跳过 PNG 绘图（已保存 histogram.csv 供任意工具作图）。")
        return False

    bins = np.linspace(0.0, 1.0, 51)
    ncols = 2 if compare_raw is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.4), dpi=200)
    if ncols == 1:
        axes = [axes]

    panels = [(axes[0], primary_raw, primary_label)]
    if compare_raw is not None:
        panels.append((axes[1], compare_raw, compare_label))

    for ax, raw, title in panels:
        has_split = raw["eps_metal"].size > 0 and raw["eps_diel"].size > 0
        if has_split:
            ax.hist(raw["eps_metal"], bins=bins, density=True, alpha=0.65, color="#d95f02",
                    label=f"Metal (n={raw['eps_metal'].size}, μ={raw['eps_metal'].mean():.3f})")
            ax.hist(raw["eps_diel"], bins=bins, density=True, alpha=0.55, color="#1b9e77",
                    label=f"Dielectric/BG (n={raw['eps_diel'].size}, μ={raw['eps_diel'].mean():.3f})")
        else:
            ax.hist(raw["eps_all"], bins=bins, density=True, alpha=0.7, color="#386cb0",
                    label=f"All (n={raw['eps_all'].size}, μ={raw['eps_all'].mean():.3f})")
        if gt_eps is not None:
            ax.axvline(gt_eps, color="crimson", linestyle="--", linewidth=1.8, label=f"GT ε = {gt_eps:.2f}")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Emissivity ε")
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)
    print(f"[SAVED] {out_png}")
    return True


def format_markdown(res):
    def row(name, block):
        e = block["emissivity"]
        if e["count"] == 0:
            return None
        b = block["base_color"]
        r = block["roughness"]
        return (
            f"| {name} | {e['count']} | {e['mean']:.4f} ± {e['std']:.4f} | "
            f"[{e['p05']:.3f}, {e['p95']:.3f}] | {b['mean']:.3f} | {r['mean']:.3f} |"
        )

    lines = [
        f"### 发射率统计汇总（mode={res['mode']}，N={res['num_kept']}/{res['num_total']}）",
        "",
        "| 区域 | 高斯点数 | ε 均值 ± 标准差 | ε [P5, P95] | base_color 均值 | roughness 均值 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, key in (("全场景", "all"), ("金属物体区", "metal"), ("非金属/背景区", "dielectric_bg")):
        r_str = row(name, res[key])
        if r_str:
            lines.append(r_str)

    sep = res["separability"]
    if sep["roc_auc_diel_gt_metal"] is not None:
        lines.append("")
        lines.append(
            f"- **金属/介电分离度**：ROC-AUC = **{sep['roc_auc_diel_gt_metal']:.4f}**，"
            f"直方图重叠系数 OVL = **{sep['hist_overlap_ovl']:.4f}**"
        )
    if "gt_error_all" in res:
        g = res["gt_error_all"]
        lines.append(
            f"- **相对仿真真值误差（全场景，GT ε={g['gt_eps']:.3f}）**："
            f"MAE = **{g['mae']:.4f}**，RMSE = **{g['rmse']:.4f}**，Bias = {g['bias']:+.4f}"
        )
    if "gt_error_metal" in res:
        g = res["gt_error_metal"]
        lines.append(
            f"- **相对仿真真值误差（金属物体区，GT ε={g['gt_eps']:.3f}）**："
            f"MAE = **{g['mae']:.4f}**，RMSE = **{g['rmse']:.4f}**，Bias = {g['bias']:+.4f}"
        )
    return "\n".join(lines) + "\n"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="P2: MWIR 逐点发射率统计、GT 误差与直方图分析（纯 CPU）")
    parser.add_argument("-c", "--checkpoint", type=str, required=True, help="阶段二 neilf checkpoint (.pth)")
    parser.add_argument("--compare_ckpt", type=str, default="", help="可选：对照 checkpoint（如 λ_prior=0），合并绘图对比")
    parser.add_argument("--material_prob_path", type=str, default="", help="逐点金属度 metal_prob.npy")
    parser.add_argument("--object_prob_path", type=str, default="", help="可选：逐点物体概率 object_prob.npy（当 m_obj<1 如 0.5 时优先用它划分前景/背景）")
    parser.add_argument("--metallic", type=float, default=0.0, help="标量金属度（无 metal_prob_path 时生效）")
    parser.add_argument("--emissivity_mode", choices=["lut", "analytic"], default="lut")
    parser.add_argument("--metal_thresh", type=float, default=0.5, help="划分金属区/介电区的阈值（传了 object_prob_path 时作用于 object_prob）")
    parser.add_argument("--min_opacity", type=float, default=0.0, help="过滤低不透明度浮空点的阈值（默认 0 保留全部）")
    parser.add_argument("--base_color_upper", type=float, default=0.95, help="base_color 激活上界（新代码 0.95，旧消融 0.80）")
    parser.add_argument("--gt_eps", type=float, default=None, help="可选：SRBRDF 仿真真值 ε_GT，用于计算绝对误差")
    parser.add_argument("--out_dir", type=str, default="", help="输出目录，默认 <ckpt 目录>/emissivity_analysis")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "emissivity_analysis")
    os.makedirs(out_dir, exist_ok=True)

    primary_res, primary_raw = analyze_one(
        args.checkpoint,
        material_prob_path=args.material_prob_path,
        object_prob_path=args.object_prob_path,
        metallic_scalar=args.metallic,
        mode=args.emissivity_mode,
        metal_thresh=args.metal_thresh,
        min_opacity=args.min_opacity,
        base_color_upper=args.base_color_upper,
        gt_eps=args.gt_eps,
    )

    output_obj = {"primary": primary_res}
    md_text = format_markdown(primary_res)
    save_hist_csv(os.path.join(out_dir, "emissivity_hist_primary.csv"), primary_raw)

    compare_raw = None
    if args.compare_ckpt:
        compare_res, compare_raw = analyze_one(
            args.compare_ckpt,
            material_prob_path=args.material_prob_path,
            object_prob_path=args.object_prob_path,
            metallic_scalar=args.metallic,
            mode=args.emissivity_mode,
            metal_thresh=args.metal_thresh,
            min_opacity=args.min_opacity,
            base_color_upper=args.base_color_upper,
            gt_eps=args.gt_eps,
        )
        output_obj["compare"] = compare_res
        md_text += "\n---\n\n#### 对照模型（`--compare_ckpt`）\n\n" + format_markdown(compare_res)
        save_hist_csv(os.path.join(out_dir, "emissivity_hist_compare.csv"), compare_raw)

    json_path = os.path.join(out_dir, "emissivity_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_obj, f, indent=2, ensure_ascii=False)

    md_path = os.path.join(out_dir, "emissivity_stats.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    try_plot_histograms(
        os.path.join(out_dir, "emissivity_hist.png"),
        primary_raw,
        compare_raw=compare_raw,
        gt_eps=args.gt_eps,
    )

    print("\n" + md_text)
    print(f"[SAVED] {json_path}")
    print(f"[SAVED] {md_path}")


if __name__ == "__main__":
    main()
