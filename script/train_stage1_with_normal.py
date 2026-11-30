#!/usr/bin/env python3
"""
两步串行脚本：阶段一（外形/几何训练）+ 阶段 1.5（冻结几何纯法线微调）

默认配置：
  1) 阶段一 (render): 0 -> 30,000 步，专注重建外形与清晰度（不加易炸模型的法线致密化）
  2) 阶段 1.5 (render): 30,000 -> 38,000 步（+8,000 步），完全冻结几何与外观，仅微调法线

用法示例（Windows CMD / PowerShell / Linux 通用）：
  python script/train_stage1_with_normal.py ^
      -s E:\ybq\r3dgToIR\2026-11-22\dataset\trunk ^
      -m E:\ybq\r3dgToIR\2026-11-22\work\trunk_bg

  # 先预览实际会执行的命令（不运行）：
  python script/train_stage1_with_normal.py -s <数据集> -m <工作目录> --dry_run
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def run_cmd(title: str, cmd: list, dry_run: bool = False) -> None:
    print("=" * 72)
    print(f"[{title}]")
    print(" ".join(str(c) for c in cmd))
    print("=" * 72, flush=True)
    if dry_run:
        return
    ret = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if ret.returncode != 0:
        raise SystemExit(f"[ERROR] {title} 失败，退出码: {ret.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="一键串行执行：阶段一外形训练（默认30000步）+ 冻结几何法线微调（默认8000步）"
    )
    parser.add_argument("-s", "--source_path", type=str, required=True, help="数据集路径")
    parser.add_argument(
        "-m", "--work_dir", type=str, required=True,
        help="工作根目录（自动在其下创建 stage1 和 stage1_normal 两个子目录）"
    )
    parser.add_argument("--stage1_iters", type=int, default=30000, help="阶段一外形训练总步数（默认 30000）")
    parser.add_argument("--normal_iters", type=int, default=8000, help="阶段 1.5 法线微调步数（默认 8000）")
    parser.add_argument("--densify_until_iter", type=int, default=15000, help="阶段一致密化截止步数（默认 15000）")
    parser.add_argument("--densify_grad_threshold", type=float, default=0.0002, help="阶段一致密化梯度阈值（默认 0.0002）")
    parser.add_argument("--normal_lr", type=float, default=0.005, help="阶段 1.5 法线学习率（默认 0.005）")
    parser.add_argument("--lambda_normal_render_depth", type=float, default=0.1, help="深度伪法线监督权重（默认 0.1）")
    parser.add_argument("--lambda_normal_smooth", type=float, default=0.03, help="法线边缘感知平滑权重（默认 0.03）")
    parser.add_argument("--lambda_orientation", type=float, default=0.01, help="背向法线惩罚权重（默认 0.01）")
    parser.add_argument("--vis_interval", type=int, default=1000, help="阶段 1.5 可视化拼图保存间隔（0 表示不保存，默认 1000）")
    parser.add_argument("--eval", action="store_true", help="开启训练/测试集划分（--eval）")
    parser.add_argument("--white_background", action="store_true", help="使用白色背景")
    parser.add_argument("--force_stage1", action="store_true", help="即使 stage1 已有目标 checkpoint 也强制重训")
    parser.add_argument("--dry_run", action="store_true", help="仅打印将要执行的命令，不实际运行")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    stage1_dir = work_dir / "stage1"
    normal_dir = work_dir / "stage1_normal"
    stage1_ckpt = stage1_dir / f"chkpnt{args.stage1_iters}.pth"
    total_normal_iter = args.stage1_iters + args.normal_iters
    normal_ckpt = normal_dir / f"chkpnt{total_normal_iter}.pth"

    py = sys.executable
    train_py = str(REPO_ROOT / "train.py")

    common_flags = []
    if args.eval:
        common_flags.append("--eval")
    if args.white_background:
        common_flags.append("--white_background")

    # ---------- Step 1: 阶段一外形训练 ----------
    if stage1_ckpt.exists() and not args.force_stage1:
        print(f"[SKIP] 检测到阶段一已完成，直接复用: {stage1_ckpt}")
        print("       （如需强制重训阶段一，请加 --force_stage1）")
    else:
        cmd_stage1 = [
            py, train_py,
            "-s", args.source_path,
            "-m", str(stage1_dir),
            "-t", "render",
            "--iterations", str(args.stage1_iters),
            "--densify_until_iter", str(args.densify_until_iter),
            "--densify_grad_threshold", str(args.densify_grad_threshold),
            "--densify_grad_normal_threshold", "999",
            *common_flags,
        ]
        run_cmd(f"Step 1/2: 阶段一外形训练 (0 -> {args.stage1_iters})", cmd_stage1, dry_run=args.dry_run)

    # ---------- Step 2: 阶段 1.5 冻结几何法线微调 ----------
    cmd_normal = [
        py, train_py,
        "-s", args.source_path,
        "-m", str(normal_dir),
        "-t", "render",
        "--checkpoint", str(stage1_ckpt),
        "--iterations", str(total_normal_iter),
        "--densify_until_iter", "0",
        "--position_lr_init", "0",
        "--position_lr_final", "0",
        "--scaling_lr", "0",
        "--rotation_lr", "0",
        "--opacity_lr", "0",
        "--sh_lr", "0",
        "--normal_lr", str(args.normal_lr),
        "--lambda_normal_render_depth", str(args.lambda_normal_render_depth),
        "--lambda_normal_smooth", str(args.lambda_normal_smooth),
        "--lambda_orientation", str(args.lambda_orientation),
        *common_flags,
    ]
    if args.vis_interval > 0:
        cmd_normal.extend(["--save_training_vis", "--save_training_vis_iteration", str(args.vis_interval)])

    run_cmd(
        f"Step 2/2: 阶段 1.5 冻结几何法线微调 ({args.stage1_iters} -> {total_normal_iter})",
        cmd_normal,
        dry_run=args.dry_run,
    )

    print("\n[DONE] 阶段一 + 法线微调流程结束！")
    print(f"  输出模型权重: {normal_ckpt}")
    if args.vis_interval > 0:
        print(f"  法线可视化图: {normal_dir / 'visualize'}")
    print(f"  GUI 预览命令: python gui.py -m {normal_dir} -t render")


if __name__ == "__main__":
    main()
