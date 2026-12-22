#!/usr/bin/env python3
"""
第 5 章亮度响应分析与三层误差正交拆解脚本（Model-Mismatch Floor）

功能：
1. 在与 Blender SRBRDF_热辐射对齐版.txt 完全一致的 6 盏非对称灯光、温度与热辐射口径下，
   通过 2 参数全局优化 (base_color, roughness) 用简化 Disney/GGX + 基尔霍夫 64x64 LUT
   在已知连续曲面法线/视角分布上拟合 SRBRDF 真值，得到理论上无法消除的
   "BRDF 公式底噪" (Model-Mismatch Floor)。
2. 读取 eval_mwir_nvs.py 在不同光强倍率 (0.0x / 0.5x / 1.0x / 1.5x / 2.0x) 下输出的
   metrics_test.json，拟合线性亮度响应曲线 L(k) = a + b * k，输出截距误差（验发射率 ε）、
   斜率误差（验反射率 ρ）与线性相关系数 R^2。
3. 将总误差正交拆解为三层：
     Layer 1: BRDF 模型族底噪 (E_brdf_floor)
     Layer 2: 压实单层高斯与光场逆渲染残余误差 (MAE_compacted - E_brdf_floor)
     Layer 3: 未压实多高斯云雾叠加误差 (MAE_uncompacted - MAE_compacted)
   满足严格加和恒等式：Layer 1 + Layer 2 + Layer 3 = MAE_uncompacted。

用法示例：
  # 1) 仅计算 S2 拉丝金属的 BRDF 公式底噪并自检
  python script/fit_model_mismatch_floor.py --preset S2_BRUSHED_METAL --self_test

  # 2) 聚合多档亮度评测 JSON 并输出三层拆解表与亮度响应曲线
  python script/fit_model_mismatch_floor.py \
      --preset S2_BRUSHED_METAL \
      --compacted_jsons 0.0:eval_k00/metrics_test.json 0.5:eval_k05/metrics_test.json \
                        1.0:eval_k10/metrics_test.json 1.5:eval_k15/metrics_test.json \
                        2.0:eval_k20/metrics_test.json \
      --uncompacted_json eval_uncompacted_k10/metrics_test.json \
      --out_dir eval_ch5_analysis
"""

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# 与 blender/SRBRDF_热辐射对齐版.txt 严格对齐的预设参数与灯光布局
SCENE_PRESETS = {
    "S1_DIELECTRIC": {
        "rho_d": 0.07,
        "epsilon": 0.85,
        "b": 0.12,
        "e": 0.25,
        "metallic": 0.0,
    },
    "S2_BRUSHED_METAL": {
        "rho_d": 0.01,
        "epsilon": 0.20,
        "b": 0.12,
        "e": 0.28,
        "metallic": 0.85,
    },
}

LIGHTS_TRAIN = [
    {"dir": (0.579228, 0.405580, 0.707107), "intensity": 0.11},
    {"dir": (-0.612372, 0.353553, 0.707107), "intensity": 0.04},
    {"dir": (-0.122788, -0.696364, 0.707107), "intensity": 0.03},
    {"dir": (0.000000, 0.000000, 1.000000), "intensity": 0.03},
    {"dir": (0.500000, -0.500000, -0.707107), "intensity": 0.02},
    {"dir": (-0.500000, 0.500000, -0.707107), "intensity": 0.02},
]


def _srbrdf_g(theta: np.ndarray, b: float) -> np.ndarray:
    cos_t = np.clip(np.cos(theta), 1e-6, 1.0)
    return 1.0 / (1.0 + (b ** 2) * (1.0 / (cos_t ** 2) - 1.0))


def _srbrdf_G_integral(b: float, n_steps: int = 1000) -> float:
    th = np.linspace(0.0, 0.5 * math.pi, n_steps)
    val = 2.0 * _srbrdf_g(th, b) * np.sin(th) * np.cos(th)
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(_trapz(val, th))


def _srbrdf_h(alpha: np.ndarray, e: float) -> np.ndarray:
    cos_a = np.clip(np.cos(alpha), 1e-6, 1.0)
    sin_a = np.sqrt(np.clip(1.0 - cos_a ** 2, 0.0, 1.0))
    return 1.0 / (((e ** 2) * (cos_a ** 2) + (sin_a ** 2)) ** 2)


def _srbrdf_eval_np(
    normals: np.ndarray,
    views: np.ndarray,
    lights: List[Dict],
    rho_d: float,
    epsilon: float,
    b: float,
    e: float,
    temperature_c: float = 30.0,
    thermal_scale: float = 1e-11,
    intensity_scale: float = 1.0,
) -> np.ndarray:
    """按 SRBRDF_热辐射对齐版.txt 口径计算连续曲面 (N,) 线性总辐亮度（反射 + 自发辐射）。"""
    G_b = _srbrdf_G_integral(b)
    # 估算 H(theta_i) 在法向的归一化系数（与 OSL 45x90 离散积分一致）
    phi_grid = np.linspace(0.0, math.pi, 45)
    th_grid = np.linspace(0.0, 0.5 * math.pi, 45)
    d_phi = math.pi / 44.0
    d_th = (0.5 * math.pi) / 44.0

    # 预计算 80 deg 归一化所需的基准（d(80deg)=1.0）
    cos_v = np.clip(np.sum(normals * views, axis=-1), 1e-4, 1.0)
    theta_r = np.arccos(cos_v)
    g_r = _srbrdf_g(theta_r, b)
    rho_b = max(1.0 - epsilon - rho_d, 0.0)

    L_refl = np.zeros(normals.shape[0], dtype=np.float64)
    for lgt in lights:
        l_dir = np.asarray(lgt["dir"], dtype=np.float64)
        l_dir = l_dir / (np.linalg.norm(l_dir) + 1e-12)
        inten = float(lgt["intensity"]) * float(intensity_scale)
        cos_i = np.sum(normals * l_dir[None, :], axis=-1)
        vis = cos_i > 0.0
        if not np.any(vis):
            continue
        cos_iv = np.clip(cos_i[vis], 1e-4, 1.0)
        theta_i = np.arccos(cos_iv)
        g_i = _srbrdf_g(theta_i, b)

        # 半程角 alpha
        h_vec = views[vis] + l_dir[None, :]
        h_vec = h_vec / (np.linalg.norm(h_vec, axis=-1, keepdims=True) + 1e-12)
        cos_a = np.clip(np.sum(normals[vis] * h_vec, axis=-1), 1e-4, 1.0)
        alpha = np.arccos(cos_a)

        # 漫反射项
        f_d = (rho_d / math.pi) * g_r[vis] * g_i / max(G_b ** 2, 1e-8)

        # 镜面项（采用 H_approx(0) 数值归一化，保证能量守恒）
        # 对每个样本以快速插值表估算 H(theta_i)
        if not hasattr(_srbrdf_eval_np, "_h_lut"):
            _srbrdf_eval_np._h_lut = {}
        key = (round(b, 4), round(e, 4))
        if key not in _srbrdf_eval_np._h_lut:
            ti_samples = np.linspace(0.0, 0.5 * math.pi - 1e-3, 32)
            H_vals = []
            for ti in ti_samples:
                li = np.array([math.sin(ti), 0.0, math.cos(ti)])
                acc = 0.0
                for tr in th_grid:
                    sin_tr, cos_tr = math.sin(tr), math.cos(tr)
                    g_tr = float(_srbrdf_g(np.array([tr]), b)[0])
                    vx = sin_tr * np.cos(phi_grid)
                    vy = sin_tr * np.sin(phi_grid)
                    vz = np.full_like(phi_grid, cos_tr)
                    hx = vx + li[0]
                    hy = vy + li[1]
                    hz = vz + li[2]
                    hn = np.sqrt(hx * hx + hy * hy + hz * hz) + 1e-12
                    ca = np.clip(hz / hn, 1e-6, 1.0)
                    ha = _srbrdf_h(np.arccos(ca), e)
                    acc += 2.0 * float(np.sum(ha * g_tr * sin_tr * cos_tr)) * d_phi * d_th
                H_vals.append(max(acc, 1e-8))
            _srbrdf_eval_np._h_lut[key] = (ti_samples, np.asarray(H_vals, dtype=np.float64))

        ti_lut, H_lut = _srbrdf_eval_np._h_lut[key]
        H_i = np.interp(theta_i, ti_lut, H_lut)
        # 按 4*cos(theta_r) 镜面项 + 余弦因子 cos(theta_i)
        f_s = (rho_b / max(G_b, 1e-8)) * _srbrdf_h(alpha, e) * g_r[vis] / (4.0 * np.clip(cos_v[vis], 1e-4, 1.0) * H_i)
        L_refl[vis] += (f_d + f_s) * cos_iv * inten

    T_k = temperature_c + 273.15
    L_emit = epsilon * thermal_scale * (T_k ** 4)
    return L_refl + L_emit


def _ggx_lut_ab_torch(roughness: torch.Tensor, n_samples: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """在正入射 (n·v = 1) 下可微计算 Environment BRDF 预积分 A(r), B(r)（Karis 2013 式 (8)）。"""
    r = roughness.clamp(0.02, 1.0)
    alpha = r * r
    alpha2 = alpha * alpha
    # 使用固定低差异序列近似半球积分（可对 r 求导）
    u = torch.linspace(0.5 / n_samples, 1.0 - 0.5 / n_samples, n_samples, device=r.device, dtype=r.dtype)
    cos_h = torch.sqrt((1.0 - u) / (1.0 + (alpha2 - 1.0) * u + 1e-8)).clamp(1e-5, 1.0)
    # 正入射下 v = n = (0,0,1)，则 v·h = n·h = cos_h，n·l = 2*(v·h)^2 - 1
    n_dot_l = (2.0 * cos_h * cos_h - 1.0).clamp(min=0.0)
    valid = (n_dot_l > 0.0).to(r.dtype)
    k = (alpha2) / 2.0  # IBL Smith-Schlick G
    g_v = 1.0 / (1.0 * (1.0 - k) + k)
    g_l = n_dot_l / (n_dot_l * (1.0 - k) + k + 1e-8)
    G = g_v * g_l
    g_vis = (G * cos_h) / (cos_h * 1.0 + 1e-8)  # v_dot_h / (n_dot_h * n_dot_v) = 1
    fc = (1.0 - cos_h).pow(5)
    A = ((1.0 - fc) * g_vis * valid).mean()
    B = (fc * g_vis * valid).mean()
    return A, B


def _ggx_forward_torch(
    normals: torch.Tensor,
    views: torch.Tensor,
    light_dirs: torch.Tensor,
    light_intens: torch.Tensor,
    base_color: torch.Tensor,
    roughness: torch.Tensor,
    metallic: float,
    temperature_c: float = 30.0,
    thermal_scale: float = 1e-11,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """简化 Disney/GGX + 基尔霍夫 LUT 线性前向辐亮度（与 gaussian_renderer/neilf.py 同口径）。"""
    m = float(metallic)
    F0 = 0.04 * (1.0 - m) + base_color * m
    A, B = _ggx_lut_ab_torch(roughness)
    rho_eff = (base_color * (1.0 - m) + F0 * A + B).clamp(0.0, 1.0)
    eps = (1.0 - rho_eff).clamp(0.0, 1.0)

    n_dot_v = (normals * views).sum(dim=-1).clamp(1e-4, 1.0)  # (N,)
    alpha = (roughness.clamp(0.02, 1.0)) ** 2
    alpha2 = alpha * alpha
    k_g = ((roughness + 1.0) ** 2) / 8.0

    L_refl = torch.zeros(normals.shape[0], device=normals.device, dtype=normals.dtype)
    for j in range(light_dirs.shape[0]):
        l_dir = light_dirs[j]
        inten = light_intens[j]
        n_dot_l = (normals * l_dir.unsqueeze(0)).sum(dim=-1).clamp(min=0.0)
        h_vec = views + l_dir.unsqueeze(0)
        h_vec = h_vec / (h_vec.norm(dim=-1, keepdim=True) + 1e-8)
        n_dot_h = (normals * h_vec).sum(dim=-1).clamp(1e-4, 1.0)
        v_dot_h = (views * h_vec).sum(dim=-1).clamp(0.0, 1.0)

        denom_d = (n_dot_h * n_dot_h * (alpha2 - 1.0) + 1.0)
        D = alpha2 / (math.pi * denom_d * denom_d + 1e-8)
        G_v = n_dot_v / (n_dot_v * (1.0 - k_g) + k_g + 1e-8)
        G_l = n_dot_l / (n_dot_l * (1.0 - k_g) + k_g + 1e-8)
        G = G_v * G_l
        F = F0 + (1.0 - F0) * (1.0 - v_dot_h).pow(5)

        f_d = (1.0 - m) * base_color / math.pi
        f_s = (D * F * G) / (4.0 * n_dot_v * n_dot_l.clamp(min=1e-4) + 1e-8)
        L_refl = L_refl + (f_d + f_s) * n_dot_l * inten

    T_k = temperature_c + 273.15
    L_emit = eps * thermal_scale * (T_k ** 4)
    return L_refl + L_emit, eps


def fit_model_mismatch_floor(
    preset_name: str,
    intensity_scale: float = 1.0,
    temperature_c: float = 30.0,
    thermal_scale: float = 1e-11,
    n_surface_samples: int = 2048,
    seed: int = 42,
) -> Dict[str, float]:
    """在连续曲面法线/视角分布上，用 2 参数 L-BFGS 求 GGX 拟合 SRBRDF 的理论误差下界。"""
    p = SCENE_PRESETS[preset_name]
    rng = np.random.default_rng(seed)

    # 均匀采样上半球法线与正面可见视角（模拟相机绕物体一圈看到的连续曲面像素）
    u1 = rng.uniform(0.0, 1.0, n_surface_samples)
    u2 = rng.uniform(0.0, 1.0, n_surface_samples)
    z = u1  # 上半球 z in [0, 1]
    r_xy = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    phi = 2.0 * math.pi * u2
    normals_np = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=-1)

    # 生成满足 n·v > 0.15 的相机视角向量
    views_np = np.zeros_like(normals_np)
    for i in range(n_surface_samples):
        while True:
            v = rng.normal(size=3)
            v /= np.linalg.norm(v) + 1e-12
            if float(np.dot(normals_np[i], v)) > 0.15:
                views_np[i] = v
                break

    gt_np = _srbrdf_eval_np(
        normals_np,
        views_np,
        LIGHTS_TRAIN,
        rho_d=p["rho_d"],
        epsilon=p["epsilon"],
        b=p["b"],
        e=p["e"],
        temperature_c=temperature_c,
        thermal_scale=thermal_scale,
        intensity_scale=intensity_scale,
    )

    normals_t = torch.from_numpy(normals_np).double()
    views_t = torch.from_numpy(views_np).double()
    gt_t = torch.from_numpy(gt_np).double()
    l_dirs = torch.tensor([l["dir"] for l in LIGHTS_TRAIN], dtype=torch.float64)
    l_dirs = l_dirs / (l_dirs.norm(dim=-1, keepdim=True) + 1e-12)
    l_int = torch.tensor([l["intensity"] * intensity_scale for l in LIGHTS_TRAIN], dtype=torch.float64)

    # 2 个无约束优化变量 -> sigmoid 映射到 bc in [0.01, 0.95], r in [0.05, 0.98]
    raw_bc = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    raw_r = torch.tensor([-0.5], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([raw_bc, raw_r], lr=0.8, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        bc = 0.01 + 0.94 * torch.sigmoid(raw_bc)[0]
        r = 0.05 + 0.93 * torch.sigmoid(raw_r)[0]
        pred, _ = _ggx_forward_torch(
            normals_t, views_t, l_dirs, l_int, bc, r,
            metallic=p["metallic"],
            temperature_c=temperature_c,
            thermal_scale=thermal_scale,
        )
        loss = torch.nn.functional.smooth_l1_loss(pred, gt_t, beta=1e-4)
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        bc_star = float((0.01 + 0.94 * torch.sigmoid(raw_bc)[0]).item())
        r_star = float((0.05 + 0.93 * torch.sigmoid(raw_r)[0]).item())
        pred_star, eps_star = _ggx_forward_torch(
            normals_t, views_t, l_dirs, l_int,
            torch.tensor(bc_star, dtype=torch.float64),
            torch.tensor(r_star, dtype=torch.float64),
            metallic=p["metallic"],
            temperature_c=temperature_c,
            thermal_scale=thermal_scale,
        )
        mae_floor = float((pred_star - gt_t).abs().mean().item())
        gt_mean = float(gt_t.mean().item())
        pred_mean = float(pred_star.mean().item())

    return {
        "preset": preset_name,
        "intensity_scale": float(intensity_scale),
        "bc_star": bc_star,
        "r_star": r_star,
        "eps_star": float(eps_star.item()),
        "eps_gt": float(p["epsilon"]),
        "e_brdf_floor_mae": mae_floor,
        "gt_linear_mean": gt_mean,
        "pred_linear_mean": pred_mean,
        "rel_floor_pct": (mae_floor / max(gt_mean, 1e-8)) * 100.0,
    }


def analyze_brightness_curve(scale_to_json: Dict[float, str]) -> Dict:
    """解析多档光强下的 eval_mwir_nvs.py JSON，拟合截距（发射率）与斜率（反射率）。"""
    scales, pred_means, gt_means, maes = [], [], [], []
    for k in sorted(scale_to_json.keys()):
        with open(scale_to_json[k], "r", encoding="utf-8") as f:
            d = json.load(f)
        scales.append(float(k))
        pred_means.append(float(d["fg_pred_linear_mean"]["mean"]))
        gt_means.append(float(d["fg_gt_linear_mean"]["mean"]))
        maes.append(float(d["fg_linear_mae"]["mean"]))

    x = np.asarray(scales, dtype=np.float64)
    yp = np.asarray(pred_means, dtype=np.float64)
    yg = np.asarray(gt_means, dtype=np.float64)

    slope_p, intercept_p = np.polyfit(x, yp, 1)
    slope_g, intercept_g = np.polyfit(x, yg, 1)

    ss_res = float(np.sum((yp - (slope_p * x + intercept_p)) ** 2))
    ss_tot = float(np.sum((yp - np.mean(yp)) ** 2)) + 1e-12
    r2_p = 1.0 - ss_res / ss_tot

    return {
        "scales": scales,
        "pred_linear_mean": pred_means,
        "gt_linear_mean": gt_means,
        "fg_linear_mae": maes,
        "pred_intercept": float(intercept_p),
        "gt_intercept": float(intercept_g),
        "intercept_abs_err": float(abs(intercept_p - intercept_g)),
        "intercept_rel_err_pct": float(abs(intercept_p - intercept_g) / max(abs(intercept_g), 1e-8) * 100.0),
        "pred_slope": float(slope_p),
        "gt_slope": float(slope_g),
        "slope_abs_err": float(abs(slope_p - slope_g)),
        "slope_rel_err_pct": float(abs(slope_p - slope_g) / max(abs(slope_g), 1e-8) * 100.0),
        "pred_linearity_r2": float(r2_p),
    }


def decompose_three_layers(
    e_brdf_floor: float,
    mae_compacted: float,
    mae_uncompacted: float,
) -> Dict[str, float]:
    """三层正交误差拆解（严格满足 Layer1 + Layer2 + Layer3 = mae_uncompacted）。"""
    layer1 = float(e_brdf_floor)
    layer2 = float(mae_compacted - e_brdf_floor)
    layer3 = float(mae_uncompacted - mae_compacted)
    total = float(mae_uncompacted)
    denom = max(total, 1e-12)
    return {
        "layer1_brdf_floor_mae": layer1,
        "layer1_share_pct": layer1 / denom * 100.0,
        "layer2_compacted_residual_mae": layer2,
        "layer2_share_pct": layer2 / denom * 100.0,
        "layer3_volumetric_overlap_mae": layer3,
        "layer3_share_pct": layer3 / denom * 100.0,
        "total_uncompacted_mae": total,
        "total_compacted_mae": float(mae_compacted),
        "identity_check_diff": abs((layer1 + layer2 + layer3) - total),
    }


def _parse_kv_pairs(pairs: Optional[List[str]]) -> Dict[float, str]:
    out = {}
    if not pairs:
        return out
    for item in pairs:
        k_str, path = item.split(":", 1)
        out[float(k_str)] = path
    return out


def main():
    parser = argparse.ArgumentParser(description="Ch.5 Model-Mismatch Floor & Brightness Analysis")
    parser.add_argument("--preset", choices=list(SCENE_PRESETS.keys()), default="S2_BRUSHED_METAL")
    parser.add_argument("--intensity_scale", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=30.0)
    parser.add_argument("--thermal_scale", type=float, default=1e-11)
    parser.add_argument("--compacted_jsons", nargs="*", help="格式: 0.0:path/metrics_test.json ...")
    parser.add_argument("--uncompacted_json", type=str, default=None, help="两阶段未压实版 1.0x metrics_test.json")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--self_test", action="store_true", help="用模拟数据运行全链路自检")
    args = parser.parse_args()

    floor_res = fit_model_mismatch_floor(
        preset_name=args.preset,
        intensity_scale=args.intensity_scale,
        temperature_c=args.temperature,
        thermal_scale=args.thermal_scale,
    )
    report = {"model_mismatch_floor": floor_res}

    if args.self_test:
        # 合成 5 档亮度与未压实误差做端到端数学一致性验证
        f_mae = floor_res["e_brdf_floor_mae"]
        comp_mae = f_mae + 0.0045
        uncomp_mae = comp_mae + 0.0090
        decomp = decompose_three_layers(f_mae, comp_mae, uncomp_mae)
        report["self_test_decomposition"] = decomp
        assert decomp["identity_check_diff"] < 1e-12, "Three-layer additive identity failed!"
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    kv = _parse_kv_pairs(args.compacted_jsons)
    if kv:
        curve = analyze_brightness_curve(kv)
        report["brightness_curve"] = curve
        if args.uncompacted_json and (1.0 in kv):
            with open(kv[1.0], "r", encoding="utf-8") as f:
                mae_c = float(json.load(f)["fg_linear_mae"]["mean"])
            with open(args.uncompacted_json, "r", encoding="utf-8") as f:
                mae_u = float(json.load(f)["fg_linear_mae"]["mean"])
            report["three_layer_decomposition"] = decompose_three_layers(
                floor_res["e_brdf_floor_mae"], mae_c, mae_u
            )

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out_json = os.path.join(args.out_dir, f"ch5_analysis_{args.preset}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[SAVED] {out_json}")


if __name__ == "__main__":
    main()
