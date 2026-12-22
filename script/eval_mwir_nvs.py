"""P1: 中波红外（MWIR）留出视角重建与重光照定量评测脚本。

支持：
1. 阶段一（-t render）与阶段二（-t neilf，完整透传 L2 金属度、热辐射、LUT 发射率参数）；
2. 全图与前景掩码内（--masks_dir）的 PSNR / SSIM / LPIPS（均值 ± 标准差）；
3. 仿真重光照真值（Relighting GT）评测：可通过 --envmap_path 替换环境贴图，
   或通过 --gt_dir 指定与测试视角同名的新光照 GT 目录；
4. 自动导出预测图、GT 图、放大误差热图、材质分解图（base_color / roughness / emission / specular / normal），
   以及可直接粘贴进论文的 Markdown 汇总表与 JSON 指标文件。

示例：
  # 阶段一留出视角评测（M1 基线）
  python script/eval_mwir_nvs.py --eval -s <scene> -m <stage1_dir> \\
      -c <stage1_dir>/chkpnt30000.pth -t render --masks_dir <scene>/masks_ir

  # 阶段二留出视角评测（M4 完整方法）
  python script/eval_mwir_nvs.py --eval -s <scene> -m <stage2_dir> \\
      -c <stage2_dir>/chkpnt30000.pth -t neilf \\
      --material_prob_path <scene>/material_prior/metal_prob.npy \\
      --emissivity_mode lut --temperature 30 --masks_dir <scene>/masks_ir

  # 仿真场景新光照重光照 GT 定量评测（第 5 章 E5-3）
  python script/eval_mwir_nvs.py --eval -s <sim_scene> -m <stage2_dir> \\
      -c <stage2_dir>/chkpnt30000.pth -t neilf \\
      --emissivity_mode lut --temperature 30 \\
      --envmap_path env_map/new_light.hdr --gt_dir <sim_scene>/relight_gt
"""
import json
import math
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render_fn_dict
from lpipsPyTorch import lpips
from scene import GaussianModel, Scene
from scene.direct_light_map import DirectLightMap
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def find_matching_file(directory, stem):
    if not directory or not os.path.isdir(directory):
        return None
    for ext in IMAGE_EXTS:
        cand = os.path.join(directory, stem + ext)
        if os.path.isfile(cand):
            return cand
    return None


def load_mask_tensor(mask_path, height, width, device):
    """读取 2D 前景 mask（白=前景=1，黑=背景=0），返回 [1, H, W] float32 Tensor。"""
    img = Image.open(mask_path)
    arr = np.array(img)
    if arr.ndim == 3:
        arr = arr[..., 3] if arr.shape[2] == 4 else arr[..., :3].mean(axis=-1)
    arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        arr /= 255.0
    m = torch.from_numpy((arr > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    if m.shape[-2:] != (height, width):
        m = F.interpolate(m, size=(height, width), mode="nearest")
    return m.squeeze(0).to(device)  # [1, H, W]


def load_gt_override(gt_path, height, width, device):
    """从外部目录加载新光照 Relighting GT 图像，返回 [3, H, W] float32 [0, 1] Tensor。"""
    img = Image.open(gt_path).convert("RGB")
    if img.size != (width, height):
        img = img.resize((width, height), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).to(device)


def load_gt_exr_linear(exr_path, height, width, device):
    """读取 32-bit 线性 OPEN_EXR 真值，返回 (rgb_linear [3,H,W], alpha_mask [1,H,W] or None)。"""
    arr = None
    try:
        import pyexr
        arr = pyexr.read(exr_path)
    except Exception:
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        import cv2
        raw = cv2.imread(exr_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise RuntimeError(f"无法读取 EXR 文件: {exr_path}")
        if raw.ndim == 2:
            arr = np.stack([raw, raw, raw], axis=-1)
        elif raw.shape[2] == 4:
            arr = raw[:, :, [2, 1, 0, 3]]  # BGRA -> RGBA
        else:
            arr = raw[:, :, [2, 1, 0]]     # BGR -> RGB
    arr = np.asarray(arr, dtype=np.float32)
    alpha = None
    if arr.ndim == 3 and arr.shape[2] >= 4:
        alpha = torch.from_numpy(arr[:, :, 3]).unsqueeze(0).unsqueeze(0)
        if alpha.shape[-2:] != (height, width):
            alpha = F.interpolate(alpha, size=(height, width), mode="nearest")
        alpha = (alpha.squeeze(0) > 0.99).float().to(device)  # [1, H, W] 内部前景掩码
    rgb = torch.from_numpy(arr[:, :, :3]).permute(2, 0, 1).unsqueeze(0)
    if rgb.shape[-2:] != (height, width):
        rgb = F.interpolate(rgb, size=(height, width), mode="bilinear", align_corners=False)
    return rgb.squeeze(0).to(device), alpha


def make_z_rotation_matrix(yaw_deg):
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)


def compute_masked_psnr(pred, gt, mask):
    """在前景 mask 区域（mask > 0.5）内计算精确 PSNR。"""
    m = (mask > 0.5).expand_as(pred)
    if m.sum() == 0:
        return None
    mse = ((pred[m] - gt[m]) ** 2).mean().item()
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def compute_masked_ssim(pred, gt, mask):
    """在前景 mask 的紧密外接矩形内计算 SSIM（带 4px 边距，保证卷积窗口有效）。"""
    ys, xs = torch.where(mask[0] > 0.5)
    if ys.numel() == 0:
        return None
    h, w = pred.shape[-2:]
    y0 = max(int(ys.min().item()) - 4, 0)
    y1 = min(int(ys.max().item()) + 5, h)
    x0 = max(int(xs.min().item()) - 4, 0)
    x1 = min(int(xs.max().item()) + 5, w)
    if (y1 - y0) < 11 or (x1 - x0) < 11:
        return None
    crop_pred = pred[:, y0:y1, x0:x1] * mask[:, y0:y1, x0:x1]
    crop_gt = gt[:, y0:y1, x0:x1] * mask[:, y0:y1, x0:x1]
    return float(ssim(crop_pred, crop_gt).mean().item())


def make_error_heatmap(pred, gt, gain=5.0):
    """生成 5x 放大绝对误差伪彩图（蓝->绿->红），无额外依赖，输出 [3, H, W]。"""
    err = (pred - gt).abs().mean(dim=0).clamp(0.0, 1.0 / gain) * gain  # [H, W] in [0, 1]
    r = (err * 2.0 - 0.5).clamp(0.0, 1.0)
    g = (1.0 - (err * 2.0 - 1.0).abs()).clamp(0.0, 1.0)
    b = (1.0 - err * 2.0).clamp(0.0, 1.0)
    return torch.stack([r, g, b], dim=0)


def summarize(values):
    valid = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not valid:
        return {"mean": None, "std": None, "count": 0}
    arr = np.asarray(valid, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "count": int(arr.size),
    }


def fmt_stat(stat, digits=3):
    if stat["mean"] is None:
        return "-"
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def evaluate_split(
    split_name,
    views,
    gaussians,
    pipeline,
    background,
    render_fn,
    pbr_kwargs,
    out_root,
    masks_dir=None,
    gt_dir=None,
    gt_exr_dir=None,
    save_images=True,
    error_gain=5.0,
):
    if not views:
        print(f"[WARN] split '{split_name}' has 0 views; skipping.")
        return None

    split_dir = os.path.join(out_root, split_name)
    sub_dirs = {}
    if save_images:
        keys = ["pred", "gt", "error_map", "normal"]
        if gaussians.use_pbr:
            keys += ["base_color", "roughness", "emission", "specular", "lights", "render_sh"]
        for k in keys:
            d = os.path.join(split_dir, k)
            os.makedirs(d, exist_ok=True)
            sub_dirs[k] = d

    per_view = []
    full_psnr, full_ssim, full_lpips = [], [], []
    fg_psnr, fg_ssim = [], []
    fg_lin_mae, fg_pred_lin_mean, fg_gt_lin_mean = [], [], []
    fg_num_contrib_list, fg_eps_list = [], []

    for idx, view in enumerate(tqdm(views, desc=f"Eval [{split_name}]")):
        with torch.no_grad():
            results = render_fn(view, gaussians, pipeline, background, dict_params=pbr_kwargs)
            pred = (results["pbr"] if gaussians.use_pbr else results["render"]).clamp(0.0, 1.0)

            gt_override = find_matching_file(gt_dir, view.image_name) if gt_dir else None
            if gt_override is not None:
                gt = load_gt_override(gt_override, pred.shape[1], pred.shape[2], pred.device)
            else:
                gt = view.original_image[0:3, :, :].to(pred.device).clamp(0.0, 1.0)

            p_val = float(psnr(pred, gt).mean().item())
            s_val = float(ssim(pred, gt).mean().item())
            l_val = float(lpips(pred, gt, net_type="vgg").mean().item())
            full_psnr.append(p_val)
            full_ssim.append(s_val)
            full_lpips.append(l_val)

            fg_p, fg_s = None, None
            fg_mask = None
            mask_path = find_matching_file(masks_dir, view.image_name) if masks_dir else None
            if mask_path is not None:
                fg_mask = load_mask_tensor(mask_path, pred.shape[1], pred.shape[2], pred.device)
                fg_p = compute_masked_psnr(pred, gt, fg_mask)
                fg_s = compute_masked_ssim(pred, gt, fg_mask)
                fg_psnr.append(fg_p)
                fg_ssim.append(fg_s)

            # 线性域定量指标（读取 Blender Linear EXR 真值与 neilf.py 未截断 pbr_linear）
            lin_mae, pred_lin_m, gt_lin_m = None, None, None
            eval_mask = fg_mask
            if gt_exr_dir:
                exr_cand = os.path.join(gt_exr_dir, view.image_name + ".exr")
                if os.path.isfile(exr_cand) and ("pbr_linear" in results):
                    gt_lin, exr_alpha = load_gt_exr_linear(exr_cand, pred.shape[1], pred.shape[2], pred.device)
                    if exr_alpha is not None:
                        eval_mask = exr_alpha
                    pred_lin = results["pbr_linear"]
                    if eval_mask is not None and (eval_mask > 0.5).any():
                        m3 = (eval_mask > 0.5).expand_as(pred_lin)
                        lin_mae = float((pred_lin[m3] - gt_lin[m3]).abs().mean().item())
                        pred_lin_m = float(pred_lin[m3].mean().item())
                        gt_lin_m = float(gt_lin[m3].mean().item())
                    else:
                        lin_mae = float((pred_lin - gt_lin).abs().mean().item())
                        pred_lin_m = float(pred_lin.mean().item())
                        gt_lin_m = float(gt_lin.mean().item())
                    fg_lin_mae.append(lin_mae)
                    fg_pred_lin_mean.append(pred_lin_m)
                    fg_gt_lin_mean.append(gt_lin_m)

            # 记录前景平均单像素贡献高斯数与屏幕空间发射率均值
            nc_val, eps_val = None, None
            if eval_mask is None and "opacity" in results:
                eval_mask = (results["opacity"] > 0.5).float()
            if eval_mask is not None and (eval_mask > 0.5).any():
                m1 = eval_mask > 0.5
                if "num_contrib" in results:
                    nc_tensor = results["num_contrib"].float()
                    if nc_tensor.ndim == 2:
                        nc_tensor = nc_tensor.unsqueeze(0)
                    nc_val = float(nc_tensor[m1].mean().item())
                    fg_num_contrib_list.append(nc_val)
                if "emissivity_map" in results:
                    eps_val = float(results["emissivity_map"][m1].mean().item())
                    fg_eps_list.append(eps_val)

            per_view.append({
                "index": idx,
                "image_name": view.image_name,
                "psnr": p_val,
                "ssim": s_val,
                "lpips": l_val,
                "fg_psnr": fg_p,
                "fg_ssim": fg_s,
                "fg_linear_mae": lin_mae,
                "fg_pred_linear_mean": pred_lin_m,
                "fg_gt_linear_mean": gt_lin_m,
                "fg_num_contrib": nc_val,
                "fg_emissivity": eps_val,
            })

            if save_images:
                fname = f"{view.image_name}.png"
                save_image(pred, os.path.join(sub_dirs["pred"], fname))
                save_image(gt, os.path.join(sub_dirs["gt"], fname))
                save_image(make_error_heatmap(pred, gt, gain=error_gain),
                           os.path.join(sub_dirs["error_map"], fname))
                if "normal" in results:
                    save_image((results["normal"] * 0.5 + 0.5).clamp(0, 1),
                               os.path.join(sub_dirs["normal"], fname))
                if gaussians.use_pbr:
                    save_image(results["render"].clamp(0, 1), os.path.join(sub_dirs["render_sh"], fname))
                    for k in ("base_color", "roughness", "emission", "specular", "lights"):
                        if k in results:
                            save_image(results[k].clamp(0, 1), os.path.join(sub_dirs[k], fname))

    summary = {
        "split": split_name,
        "num_views": len(views),
        "full_psnr": summarize(full_psnr),
        "full_ssim": summarize(full_ssim),
        "full_lpips": summarize(full_lpips),
        "fg_psnr": summarize(fg_psnr),
        "fg_ssim": summarize(fg_ssim),
        "fg_linear_mae": summarize(fg_lin_mae),
        "fg_pred_linear_mean": summarize(fg_pred_lin_mean),
        "fg_gt_linear_mean": summarize(fg_gt_lin_mean),
        "fg_num_contrib": summarize(fg_num_contrib_list),
        "fg_emissivity": summarize(fg_eps_list),
        "per_view": per_view,
    }

    os.makedirs(out_root, exist_ok=True)
    json_path = os.path.join(out_root, f"metrics_{split_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md_lines = [
        f"### MWIR 评测汇总（{split_name}，共 {len(views)} 视角）",
        "",
        "| 区域 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | 有效视角数 |",
        "|---|---:|---:|---:|---:|",
        f"| 全图 | {fmt_stat(summary['full_psnr'], 2)} | {fmt_stat(summary['full_ssim'], 4)} | {fmt_stat(summary['full_lpips'], 4)} | {summary['full_psnr']['count']} |",
    ]
    if summary["fg_psnr"]["count"] > 0:
        md_lines.append(
            f"| 前景（Mask 内） | {fmt_stat(summary['fg_psnr'], 2)} | {fmt_stat(summary['fg_ssim'], 4)} | - | {summary['fg_psnr']['count']} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path = os.path.join(out_root, f"metrics_{split_name}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print("\n" + md_text)
    print(f"[SAVED] {json_path}")
    print(f"[SAVED] {md_path}")
    return summary


def build_parser():
    parser = ArgumentParser(description="P1: MWIR 留出视角重建与重光照评测脚本")
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)

    parser.add_argument("-t", "--type", choices=["render", "neilf"], default="neilf")
    parser.add_argument("-c", "--checkpoint", type=str, required=True, help="待评测 checkpoint (.pth)")
    parser.add_argument("--split", choices=["test", "train", "both"], default="test",
                        help="评测划分（测留出视角请同时加 --eval）")
    parser.add_argument("--out_dir", type=str, default="", help="输出目录，默认 <model_path>/eval_mwir")
    parser.add_argument("--masks_dir", type=str, default="", help="可选：前景物体 mask 目录（用于前景区域 PSNR/SSIM）")
    parser.add_argument("--gt_dir", type=str, default="", help="可选：覆盖 GT 图像目录（如 Blender 换光照 Relighting GT）")
    parser.add_argument("--gt_exr_dir", type=str, default="", help="可选：32-bit 线性 OPEN_EXR 真值目录（用于线性域亮度 MAE 评测）")
    parser.add_argument("--envmap_path", type=str, default="", help="可选：替换新环境贴图（.hdr/.exr/.png）做重光照评测")
    parser.add_argument("--env_intensity", type=float, default=1.0, help="环境光强缩放倍率（同时支持训练 DirectLightMap 与外部 envmap）")
    parser.add_argument("--env_yaw_deg", type=float, default=0.0, help="绕世界 Z 轴旋转训练 DirectLightMap 的方位角（度，如 90.0）")
    parser.add_argument("--disable_local_light", action="store_true", help="评测时关闭局部间接光 incidents（仿真亮度/旋转验证推荐开启）")
    parser.add_argument("--no_save_images", action="store_true", help="只算指标不保存图片")
    parser.add_argument("--error_gain", type=float, default=5.0, help="误差热图放大倍数")
    parser.add_argument("--quiet", action="store_true")

    # L2 MWIR 物理与金属先验参数（与 train.py 保持一致）
    parser.add_argument("--temperature", type=float, default=None, help="物体温度（°C）")
    parser.add_argument("--emissivity", type=float, default=None, help="外部固定发射率（仅 external 模式）")
    parser.add_argument("--emissivity_mode", choices=["external", "analytic", "lut", "auto"], default="lut")
    parser.add_argument("--thermal_scale", type=float, default=1e-11, help="热辐射标定系数（默认 1e-11，与 neilf.py 一致）")
    parser.add_argument("--material_prob_path", type=str, default="", help="逐高斯金属度文件 metal_prob.npy")
    parser.add_argument("--metallic", type=float, default=0.0, help="标量金属度（无 metal_prob_path 时生效）")
    parser.add_argument("--metallic_from_model", action="store_true")

    return parser, model, pipeline


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser, model_group, pipe_group = build_parser()
    args = parser.parse_args()
    safe_state(args.quiet)

    dataset = model_group.extract(args)
    if args.split in ("test", "both") and not getattr(dataset, "eval", False):
        dataset.eval = True
    pipeline = pipe_group.extract(args)

    gaussians = GaussianModel(dataset.sh_degree, render_type=args.type)
    scene = Scene(dataset, gaussians, shuffle=False)
    iteration = gaussians.create_from_ckpt(args.checkpoint, restore_optimizer=False)
    print(f"[INFO] Loaded {args.checkpoint} (iter={iteration}, N={gaussians.get_xyz.shape[0]})")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    pbr_kwargs = {}
    if gaussians.use_pbr:
        gaussians.update_visibility(pipeline.sample_num)
        pbr_kwargs["sample_num"] = pipeline.sample_num
        pbr_kwargs["thermal_scale"] = args.thermal_scale
        pbr_kwargs["metallic"] = args.metallic
        pbr_kwargs["metallic_from_model"] = args.metallic_from_model
        pbr_kwargs["disable_local_light"] = args.disable_local_light

        if args.envmap_path:
            from scene.envmap import EnvLight
            print(f"[INFO] Using external relighting envmap: {args.envmap_path} (scale={args.env_intensity})")
            env_light = EnvLight(path=args.envmap_path, scale=args.env_intensity).cuda()
            pbr_kwargs["env_light"] = env_light
        else:
            direct_env_light = DirectLightMap(dataset.env_resolution)
            env_ckpt = os.path.join(
                os.path.dirname(args.checkpoint),
                "env_light_" + os.path.basename(args.checkpoint),
            )
            if os.path.exists(env_ckpt):
                direct_env_light.create_from_ckpt(env_ckpt, restore_optimizer=False)
                print(f"[INFO] Loaded env_light checkpoint: {env_ckpt}")
            else:
                print(f"[WARN] env_light checkpoint not found at {env_ckpt}; using default init.")
            direct_env_light.scale = float(args.env_intensity)
            if abs(args.env_yaw_deg) > 1e-6:
                direct_env_light.transform = make_z_rotation_matrix(args.env_yaw_deg).cuda()
                print(f"[INFO] Applied DirectLightMap yaw rotation: {args.env_yaw_deg}°")
            if abs(args.env_intensity - 1.0) > 1e-6:
                print(f"[INFO] Applied DirectLightMap intensity scale: {args.env_intensity}x")
            pbr_kwargs["env_light"] = direct_env_light

        if args.temperature is not None:
            pbr_kwargs["object_temperature"] = args.temperature
        if args.emissivity_mode != "external":
            pbr_kwargs["emissivity_mode"] = args.emissivity_mode
        elif args.emissivity is not None:
            pbr_kwargs["emissivity"] = args.emissivity

        if args.material_prob_path:
            metal_prob = np.load(args.material_prob_path).reshape(-1)
            if metal_prob.shape[0] != gaussians.get_xyz.shape[0]:
                raise ValueError(
                    f"metal_prob 长度 ({metal_prob.shape[0]}) 与高斯点数 ({gaussians.get_xyz.shape[0]}) 不一致"
                )
            pbr_kwargs["metal_prob"] = torch.from_numpy(metal_prob).float().cuda()

    out_root = args.out_dir or os.path.join(dataset.model_path, "eval_mwir")
    render_fn = render_fn_dict[args.type]

    if args.split in ("test", "both"):
        evaluate_split(
            "test", scene.getTestCameras(), gaussians, pipeline, background,
            render_fn, pbr_kwargs, out_root,
            masks_dir=args.masks_dir or None,
            gt_dir=args.gt_dir or None,
            gt_exr_dir=args.gt_exr_dir or None,
            save_images=not args.no_save_images,
            error_gain=args.error_gain,
        )
    if args.split in ("train", "both"):
        evaluate_split(
            "train", scene.getTrainCameras(), gaussians, pipeline, background,
            render_fn, pbr_kwargs, out_root,
            masks_dir=args.masks_dir or None,
            gt_dir=args.gt_dir or None,
            gt_exr_dir=args.gt_exr_dir or None,
            save_images=not args.no_save_images,
            error_gain=args.error_gain,
        )


if __name__ == "__main__":
    main()
