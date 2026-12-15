"""P3 离线评测脚本：第 4 章实验 E4-4（VLM 可见光语义金属度前端准确率与混淆矩阵评测）。

零外部依赖（仅用 Python 标准库，复用 query_vlm_metalness.py 的调用与聚合逻辑），纯 CPU 可运行。

目录与标注 CSV 格式示例：
    benchmark_vlm/
    ├── gt.csv
    ├── stainless_cup/       (2-3 张可见光照片)
    ├── plaster_bust/
    └── ...

gt.csv 表头（UTF-8 / UTF-8-BOM 均可）：
    object,is_metal,category,note
    stainless_cup,1,bare_metal,拉丝不锈钢保温杯
    plaster_bust,0,dielectric,白色哑光石膏像
    painted_truck,0,hard_case,厚漆合金玩具车（MWIR 下等效非金属）

常用命令：
    # 1. 根据子目录一键生成空白标注模板 gt.csv
    python script/eval_vlm_benchmark.py --benchmark_dir datasets/vlm_bench --init_template

    # 2. 本地校验目录与 CSV（不联网、不花额度）
    python script/eval_vlm_benchmark.py --benchmark_dir datasets/vlm_bench --gt_csv datasets/vlm_bench/gt.csv --dry_run

    # 3. 正式评测并输出表 4-4 所需 Markdown/CSV/JSON
    set DASHSCOPE_API_KEY=sk-xxx
    python script/eval_vlm_benchmark.py --benchmark_dir datasets/vlm_bench --gt_csv datasets/vlm_bench/gt.csv --out_dir results/vlm_eval
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import query_vlm_metalness as qvm  # noqa: E402


def parse_bool_label(raw: str) -> int:
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "metal", "是", "金属"):
        return 1
    if val in ("0", "false", "no", "nonmetal", "dielectric", "否", "非金属"):
        return 0
    raise ValueError(f"无法解析 is_metal 标注值: {raw!r}（请使用 1/0 或 true/false）")


def init_template_csv(benchmark_dir: Path, out_csv: Path) -> None:
    if not benchmark_dir.is_dir():
        sys.exit(f"[ERROR] 目录不存在: {benchmark_dir}")
    subdirs = sorted([p for p in benchmark_dir.iterdir() if p.is_dir()])
    if not subdirs:
        sys.exit(f"[ERROR] {benchmark_dir} 下未找到任何物体子目录")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["object", "is_metal", "category", "note"])
        for d in subdirs:
            imgs = qvm.list_images(str(d))
            writer.writerow([d.name, "", "", f"{len(imgs)} images"])
    print(f"[DONE] 已生成标注模板（共 {len(subdirs)} 个物体）: {out_csv}")
    print("       请填写 is_metal 列（1=金属, 0=非金属）后再运行评测。")


def load_gt_csv(gt_csv: Path):
    rows = []
    with open(gt_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "object" not in reader.fieldnames or "is_metal" not in reader.fieldnames:
            sys.exit(f"[ERROR] {gt_csv} 必须包含表头列: object, is_metal")
        for idx, row in enumerate(reader, start=2):
            obj = (row.get("object") or "").strip()
            if not obj:
                continue
            try:
                gt = parse_bool_label(row["is_metal"])
            except ValueError as e:
                sys.exit(f"[ERROR] {gt_csv} 第 {idx} 行（{obj}）: {e}")
            rows.append({
                "object": obj,
                "subdir": (row.get("subdir") or obj).strip(),
                "gt_is_metal": gt,
                "category": (row.get("category") or "").strip(),
                "note": (row.get("note") or "").strip(),
            })
    if not rows:
        sys.exit(f"[ERROR] {gt_csv} 中没有有效样本行")
    return rows


def compute_metrics(records):
    tp = fp = tn = fn = 0
    for r in records:
        if r["pred_is_metal"] is None:
            continue
        gt, pred = r["gt_is_metal"], r["pred_is_metal"]
        if gt == 1 and pred == 1:
            tp += 1
        elif gt == 0 and pred == 1:
            fp += 1
        elif gt == 0 and pred == 0:
            tn += 1
        elif gt == 1 and pred == 0:
            fn += 1
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "evaluated": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def write_summary_md(out_path: Path, args, metrics: dict, records: list) -> None:
    lines = [
        "# E4-4 VLM 语义金属度前端评测报告",
        "",
        f"- 模型：`{args.model}`",
        f"- 判定阈值：`metal_prob >= {args.threshold}` 判为金属",
        f"- 每物体采样图数上限：`{args.max_images}`",
        f"- 有效评测物体数：`{metrics['evaluated']} / {len(records)}`",
        "",
        "## 1. 总体指标（对应表 4-4）",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| Accuracy（准确率） | {metrics['accuracy'] * 100:.2f}% ({metrics['tp'] + metrics['tn']}/{metrics['evaluated']}) |",
        f"| Precision（精确率） | {metrics['precision'] * 100:.2f}% |",
        f"| Recall（召回率） | {metrics['recall'] * 100:.2f}% |",
        f"| F1-Score | {metrics['f1'] * 100:.2f}% |",
        "",
        "## 2. 混淆矩阵",
        "",
        "| 真实 \\\\ 预测 | 预测：金属 (1) | 预测：非金属 (0) |",
        "|---|---|---|",
        f"| **真实：金属 (1)** | TP = {metrics['tp']} | FN = {metrics['fn']} |",
        f"| **真实：非金属 (0)** | FP = {metrics['fp']} | TN = {metrics['tn']} |",
        "",
        "## 3. 逐物体明细与错例分析",
        "",
        "| 物体 | 类别 | 真值 | 预测 | `metallic` | `confidence` | 结果 | 备注/错因 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        gt_s = "金属" if r["gt_is_metal"] == 1 else "非金属"
        if r["pred_is_metal"] is None:
            pred_s, ok_s, m_s, c_s = "FAILED", "ERROR", "-", "-"
        else:
            pred_s = "金属" if r["pred_is_metal"] == 1 else "非金属"
            ok_s = "✓" if r["pred_is_metal"] == r["gt_is_metal"] else "✗ 误判"
            m_s = f"{r['metallic']:.3f}"
            c_s = f"{r['confidence']:.2f}"
        note = r.get("error") or r.get("note") or ""
        lines.append(f"| {r['object']} | {r['category'] or '-'} | {gt_s} | {pred_s} | {m_s} | {c_s} | {ok_s} | {note} |")

    if metrics["evaluated"] < 30:
        lines.extend([
            "",
            "> 注：当前样本量 `< 30`，论文中请定位为“代表性物体可行性验证与典型错例分析”。",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="E4-4 VLM 可见光金属度判别批量基准评测（P3）")
    parser.add_argument("--benchmark_dir", required=True, help="包含各物体子目录的根目录")
    parser.add_argument("--gt_csv", default="", help="人工标注 CSV（默认 <benchmark_dir>/gt.csv）")
    parser.add_argument("--init_template", action="store_true",
                        help="扫描 benchmark_dir 子目录生成空白 gt.csv 模板后退出")
    parser.add_argument("--out_dir", default="", help="输出目录（默认 <benchmark_dir>/vlm_eval_out）")
    parser.add_argument("--model", default=qvm.DEFAULT_MODEL)
    parser.add_argument("--base_url", default=qvm.DEFAULT_BASE_URL)
    parser.add_argument("--api_key", default="")
    parser.add_argument("--max_images", type=int, default=2, help="每个物体抽取的可见光图片数")
    parser.add_argument("--threshold", type=float, default=0.5, help="二分类判定阈值")
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--dry_run", action="store_true", help="只检查标注与图片完整性，不联网")
    args = parser.parse_args()

    bench_dir = Path(args.benchmark_dir).resolve()
    gt_csv = Path(args.gt_csv).resolve() if args.gt_csv else bench_dir / "gt.csv"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else bench_dir / "vlm_eval_out"

    if args.init_template:
        init_template_csv(bench_dir, gt_csv)
        return

    if not gt_csv.is_file():
        sys.exit(f"[ERROR] 标注文件不存在: {gt_csv}（可先加 --init_template 生成模板）")

    items = load_gt_csv(gt_csv)
    api_key = args.api_key or qvm.API_KEY or os.environ.get("DASHSCOPE_API_KEY", "")
    if not api_key and not args.dry_run:
        sys.exit("[ERROR] 缺少 API key：请传 --api_key 或设置环境变量 DASHSCOPE_API_KEY")

    # 校验每个物体的图片目录
    prepared = []
    for item in items:
        obj_dir = bench_dir / item["subdir"]
        if not obj_dir.is_dir():
            sys.exit(f"[ERROR] 缺少物体图片目录: {obj_dir}")
        imgs = qvm.pick_evenly(qvm.list_images(str(obj_dir)), args.max_images)
        if not imgs:
            sys.exit(f"[ERROR] 物体目录为空（无图片）: {obj_dir}")
        prepared.append((item, imgs))

    print(f"[INFO] 共载入 {len(prepared)} 个物体（金属={sum(x['gt_is_metal'] for x, _ in prepared)}，"
          f"非金属={sum(1 - x['gt_is_metal'] for x, _ in prepared)}），模型={args.model}")

    if args.dry_run:
        qvm.call_vlm(prepared[0][1][0], args, api_key)
        print("[DRY_RUN] 标注 CSV、全部物体图片目录与 VLM 请求构造均校验通过，未联网。")
        return

    records = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    for item, imgs in prepared:
        per_img, errs = [], []
        for img_path in imgs:
            try:
                res, usage = qvm.call_vlm(img_path, args, api_key)
                per_img.append(res)
                for k in usage_total:
                    usage_total[k] += int(usage.get(k, 0))
            except Exception as e:
                errs.append(f"{os.path.basename(img_path)}: {e}")

        if not per_img:
            rec = {
                **item,
                "pred_is_metal": None,
                "metallic": None,
                "confidence": None,
                "num_ok": 0,
                "num_total": len(imgs),
                "per_image": [],
                "error": "; ".join(errs),
            }
            print(f"  [FAIL] {item['object']}: {rec['error']}")
        else:
            agg = qvm.aggregate(per_img)
            pred = 1 if agg["metallic"] >= args.threshold else 0
            rec = {
                **item,
                "pred_is_metal": pred,
                "metallic": agg["metallic"],
                "confidence": agg["confidence"],
                "num_ok": len(per_img),
                "num_total": len(imgs),
                "per_image": per_img,
                "error": "; ".join(errs),
            }
            tag = "OK" if pred == item["gt_is_metal"] else "WRONG"
            print(f"  [{tag:5s}] {item['object']}: gt={item['gt_is_metal']} pred={pred} "
                  f"(metallic={agg['metallic']:.3f}, conf={agg['confidence']:.2f})")
        records.append(rec)

    metrics = compute_metrics(records)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "vlm_benchmark_results.json"
    json_path.write_text(json.dumps({
        "model": args.model,
        "threshold": args.threshold,
        "max_images": args.max_images,
        "metrics": metrics,
        "usage": usage_total,
        "records": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "vlm_benchmark_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["object", "category", "gt_is_metal", "pred_is_metal",
                         "metallic", "confidence", "correct", "note", "error"])
        for r in records:
            correct = "" if r["pred_is_metal"] is None else int(r["pred_is_metal"] == r["gt_is_metal"])
            writer.writerow([r["object"], r["category"], r["gt_is_metal"], r["pred_is_metal"],
                             r["metallic"], r["confidence"], correct, r["note"], r["error"]])

    md_path = out_dir / "vlm_benchmark_summary.md"
    write_summary_md(md_path, args, metrics, records)

    print(f"\n[DONE] Accuracy={metrics['accuracy']*100:.2f}% "
          f"Precision={metrics['precision']*100:.2f}% Recall={metrics['recall']*100:.2f}% "
          f"F1={metrics['f1']*100:.2f}% (TP={metrics['tp']} FP={metrics['fp']} "
          f"TN={metrics['tn']} FN={metrics['fn']})")
    print(f"       输出目录: {out_dir}")


if __name__ == "__main__":
    main()
