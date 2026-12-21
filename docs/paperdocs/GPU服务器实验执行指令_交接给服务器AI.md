# GPU 服务器实验执行交接手册（直接交给服务器 AI 执行）

> **致服务器 AI**：请严格按本文档顺序执行，**不要自行修改物理公式、光照参数或数据集文件**。每完成一个阶段，请把关键评测指标（JSON 路径 + 汇总表）记录到 `E:\ybq\r3dgToIR\2026-11-22\work\ch3_ch5_results_summary.md`，供本地汇总回填硕士毕业论文第 3、4、5 章。

---

## 0. 目录约定与前置检查（先执行）

### 0.1 数据集拷贝位置
请确认用户已将本地渲染好的两个仿真数据集文件夹拷贝到服务器以下路径（与现有 `trunk` 并列）：
- `E:\ybq\r3dgToIR\2026-11-22\dataset\S1_dielectric`
- `E:\ybq\r3dgToIR\2026-11-22\dataset\S2_brushed_metal`

每个仿真目录内部结构应为：
```text
S1_dielectric/ (或 S2_brushed_metal/)
├── transforms_train.json     # 100 视角（1.0x, yaw=0°）
├── transforms_test.json      # 20 视角（1.0x, yaw=0°）
├── scene_meta.json           # S1: metallic=0.0; S2: metallic=0.85
├── train/                    # train_0000.png ~ train_0099.png (800x800 RGBA)
├── test/                     # test_0000.png ~ test_0019.png (800x800 RGBA)
└── exr_gt/                   # 8 组 32-bit Linear EXR 真值（每组 20 张 test_0000.exr~test_0019.exr）
    ├── yaw0_k00/   (0.0x 全关灯，纯热辐射真值)
    ├── yaw0_k05/   (0.5x)
    ├── yaw0_k10/   (1.0x)
    ├── yaw0_k15/   (1.5x)
    ├── yaw0_k20/   (2.0x)
    ├── yaw90_k05/  (转 90°, 0.5x)
    ├── yaw90_k10/  (转 90°, 1.0x)
    └── yaw90_k20/  (转 90°, 2.0x)
```

### 0.2 拉取最新代码与环境自检
在服务器仓库根目录执行：
```bash
git pull origin master
python train.py --help
python script/eval_mwir_nvs.py --help
python script/fit_model_mismatch_floor.py --preset S2_BRUSHED_METAL --self_test
```
**验收标准**：
- `train.py --help` 存在 `--thermal_scale`、`--disable_local_light`、`--metallic`、`--metallic_from_model`、`--apply_fg_mask`；
- `eval_mwir_nvs.py --help` 存在 `--gt_exr_dir`、`--env_intensity`、`--env_yaw_deg`、`--disable_local_light`；
- `fit_model_mismatch_floor.py --self_test` 返回 `0` 且 `identity_check_diff = 0.0`。

---

## 1. 仿真场景 `S1_dielectric` 与 `S2_brushed_metal` 通用训练参数口径

> [!IMPORTANT]
> 仿真数据由 Blender RGBA 透明背景渲染，务必注意以下 4 个硬性口径（**不可随意更改**）：
> 1. **必须带 `--apply_fg_mask`**（已在 `dataset_readers.py` 修复为线性辐射域透明背景合成，背景为黑）；
> 2. **温度与标定系数严格对齐 Blender**：`--temperature 30.0 --thermal_scale 1e-11`；
> 3. **阶段二必须带 `--disable_local_light`**：关闭局部球谐间接光，确保 `0.0×` 关灯和 `yaw=90°` 旋转时没有旧世界坐标下的残余烘培光；
> 4. **阶段二必须锁死几何与法线**：`--densify_until_iter 0 --position_lr_init 0 --position_lr_final 0 --normal_lr 0 --sh_lr 0 --opacity_lr 0 --scaling_lr 0 --rotation_lr 0`。

---

## 2. 实验批次 A：仿真拉丝金属 `S2_brushed_metal`（支撑第 3 章表 3-1 + 第 5 章主实验与误差拆解）

工作目录统一设为：`E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal`

### A1. 阶段 1a + 1b（三阶段表面压实版几何 + 法线）
```bash
python script/train_stage1_with_normal.py \
  -s E:\ybq\r3dgToIR\2026-11-22\dataset\S2_brushed_metal \
  -m E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\stage1_compacted \
  --stage1_iters 30000 --normal_iters 8000 \
  --densify_grad_threshold 0.0001 \
  --normal_lr 0.01 \
  --lambda_normal_render_depth 0.1 --lambda_normal_smooth 0.01 --lambda_orientation 0.01 \
  --eval
```
*(注意：如果 `train_stage1_with_normal.py` 内部未透传 `--apply_fg_mask`，请先检查该脚本并在其调用的 `train.py` 参数中确保带有 `--apply_fg_mask`；或者直接用 `train.py` 跑 30k + 8k。产出检查点记为 `CKPT_S2_COMPACTED`，即 `...\stage1_normal\chkpnt38000.pth`。)*

### A2. 对比基线几何：`uncompacted`（两阶段云雾态，不压实、不做独立法线微调）
```bash
python train.py \
  -s E:\ybq\r3dgToIR\2026-11-22\dataset\S2_brushed_metal \
  -m E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\stage1_uncompacted \
  -t render --iterations 30000 --apply_fg_mask --eval \
  --densify_grad_threshold 0.0002 \
  --lambda_depth_var 0 --lambda_point_entropy 0 --lambda_depth_smooth 0
```
产出检查点记为 `CKPT_S2_UNCOMPACTED`（`chkpnt30000.pth`）。

### A3. 阶段二 4 组变体训练（每次 20k 步）
1. **本文完整版 (`S2_full`)**：`CKPT_S2_COMPACTED` + `--emissivity_mode lut` + `--metallic 0.85` + 基色上界 `0.95`
```bash
python train.py \
  -s E:\ybq\r3dgToIR\2026-11-22\dataset\S2_brushed_metal \
  -m E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\stage2_full \
  -t neilf -c <CKPT_S2_COMPACTED> --iterations 58000 \
  --apply_fg_mask --eval --disable_local_light \
  --densify_until_iter 0 --position_lr_init 0 --position_lr_final 0 \
  --normal_lr 0 --sh_lr 0 --opacity_lr 0 --scaling_lr 0 --rotation_lr 0 \
  --emissivity_mode lut --temperature 30.0 --thermal_scale 1e-11 \
  --metallic 0.85 --lambda_material_prior 0.01 --lambda_emission_sep 0.03 \
  --lambda_base_color_smooth 0.1 --lambda_roughness_smooth 0.05 \
  --lambda_light_smooth 0.1 --lambda_light 0.01 --lambda_env_smooth 0.01 \
  --sample_num 32 --env_resolution 16 --env_lr 0.1 --roughness_lr 0.01
```
2. **消融 1 (`S2_analytic`)**：同 `S2_full`，仅把 `--emissivity_mode lut` 改为 `--emissivity_mode analytic`，输出目录改为 `stage2_analytic`。
3. **消融 2 (`S2_uncompacted`)**：同 `S2_full`，仅把 `-c` 换为 `<CKPT_S2_UNCOMPACTED>`、`--iterations 50000`，输出目录改为 `stage2_uncompacted`。
4. **消融 3 (`S2_ub080`)**：临时将 `scene/gaussian_model.py` 中 `get_base_color` 的上界从 `0.95` 改为 `0.80`，跑完 `stage2_ub080` 后**立刻还原回 `0.95`**。

### A4. `S2` 评测（8 组 EXR 亮度/旋转大考 + 3 个消融基线 1.0× 评测）
对 **`S2_full`** 依次跑完 8 组 EXR 评测（循环以下 8 组参数）：
| 目录后缀 | `--env_yaw_deg` | `--env_intensity` | `--gt_exr_dir` |
| :--- | :---: | :---: | :--- |
| `yaw0_k00` | `0.0` | `0.0` | `...\S2_brushed_metal\exr_gt\yaw0_k00` |
| `yaw0_k05` | `0.0` | `0.5` | `...\S2_brushed_metal\exr_gt\yaw0_k05` |
| `yaw0_k10` | `0.0` | `1.0` | `...\S2_brushed_metal\exr_gt\yaw0_k10` |
| `yaw0_k15` | `0.0` | `1.5` | `...\S2_brushed_metal\exr_gt\yaw0_k15` |
| `yaw0_k20` | `0.0` | `2.0` | `...\S2_brushed_metal\exr_gt\yaw0_k20` |
| `yaw90_k05` | `90.0` | `0.5` | `...\S2_brushed_metal\exr_gt\yaw90_k05` |
| `yaw90_k10` | `90.0` | `1.0` | `...\S2_brushed_metal\exr_gt\yaw90_k10` |
| `yaw90_k20` | `90.0` | `2.0` | `...\S2_brushed_metal\exr_gt\yaw90_k20` |

单次评测命令模板：
```bash
python script/eval_mwir_nvs.py \
  -s E:\ybq\r3dgToIR\2026-11-22\dataset\S2_brushed_metal \
  -m E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\stage2_full \
  -t neilf -c E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\stage2_full\chkpnt58000.pth \
  --split test --apply_fg_mask --disable_local_light \
  --emissivity_mode lut --temperature 30.0 --thermal_scale 1e-11 --metallic 0.85 \
  --env_yaw_deg <YAW> --env_intensity <K> \
  --gt_exr_dir E:\ybq\r3dgToIR\2026-11-22\dataset\S2_brushed_metal\exr_gt\<COND> \
  --out_dir E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\eval_full\<COND>
```
对 `S2_analytic`、`S2_ub080`、`S2_uncompacted` 至少各跑 `yaw0_k10`（1.0×）评测（并记录 `fg_emissivity`、`fg_psnr`、`fg_linear_mae`、`fg_num_contrib`）。

### A5. 运行第 5 章三层正交误差拆解
```bash
python script/fit_model_mismatch_floor.py \
  --preset S2_BRUSHED_METAL \
  --compacted_jsons \
    0.0:E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\eval_full\yaw0_k00\metrics_test.json \
    0.5:E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\eval_full\yaw0_k05\metrics_test.json \
    1.0:E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\eval_full\yaw0_k10\metrics_test.json \
    1.5:E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\eval_full\yaw0_k15\metrics_test.json \
    2.0:E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\eval_full\yaw0_k20\metrics_test.json \
  --uncompacted_json E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\eval_uncompacted\yaw0_k10\metrics_test.json \
  --out_dir E:\ybq\r3dgToIR\2026-11-22\work\S2_brushed_metal\ch5_analysis
```

---

## 3. 实验批次 B：仿真哑光介电 `S1_dielectric`（支撑第 5 章介电亮度验证）

工作目录：`E:\ybq\r3dgToIR\2026-11-22\work\S1_dielectric`
1. 跑 `stage1_compacted`（30k + 8k，与 A1 相同，换 `-s ...\S1_dielectric`）；
2. 跑 `stage2_full`（20k，与 A3 的 `S2_full` 相同，**仅将 `--metallic 0.85` 改为 `--metallic 0.0`**）；
3. 对 `S1_full` 跑完 8 组 EXR 评测（与 A4 相同，换 `S1_dielectric` 路径和 `--metallic 0.0`）；
4. 跑 `fit_model_mismatch_floor.py --preset S1_DIELECTRIC --compacted_jsons ... --out_dir ...\S1_dielectric\ch5_analysis`。

---

## 4. 实验批次 C（可选顺手补齐）：已有真实数据 `R4`（卡车）与 `R1`（石膏像）

如服务器 GPU 空闲，顺手补齐第 3 章卡车与第 4 章石膏像的标准评测 JSON（统一用 `eval_mwir_nvs.py` 出表）：
1. **`R4`（`trunk`）**：对已有的两阶段 `uncompacted` 与三阶段完整版（`thermal_scale=2e-12`）各跑一次 `eval_mwir_nvs.py --split test`，记录 `full_psnr`、`full_ssim`、`fg_num_contrib`，用于直接回填第 3 章表 3-1。
2. **`R1`（石膏像，若服务器上已有该数据集）**：跑 `Stage 1a`、`nothermo`（`--emissivity_mode external --emissivity 0.0`）、`noprior`（`--metallic_from_model`）与 `本文完整版`（`--metallic 0.0`），各跑一次 `eval_mwir_nvs.py --split test`，记录全图/前景 PSNR·SSIM·LPIPS 与 `fg_emissivity`。

---

## 5. 最终交付物（请服务器 AI 整理汇总）

全部跑完后，请生成 `E:\ybq\r3dgToIR\2026-11-22\work\ch3_ch5_results_summary.md`，包含以下 3 张可直接复制回填论文的 Markdown 表：
1. **表 3-1 原始数据**：`S2`（`analytic`, `ub080`, `uncompacted`, `full`）的 `fg_emissivity`（以及 `|fg_emissivity - 0.20|`）、`fg_psnr`、`fg_num_contrib`，以及 `R4` 的 `uncompacted` vs `full` 的 `full_psnr`、`full_ssim`、`fg_num_contrib`。
2. **表 5-1 / 5-2 亮度响应数据**：`S1_full` 与 `S2_full` 在全部 8 组 EXR 下的 `fg_linear_mae`、`fg_pred_linear_mean`、`fg_gt_linear_mean`、`fg_psnr`，以及 `ch5_analysis_*.json` 中的截距误差、斜率误差与 $R^2$。
3. **表 5-3 三层误差拆解数据**：`ch5_analysis_S2_BRUSHED_METAL.json` 中的 `layer1_brdf_floor_mae`、`layer2_compacted_residual_mae`、`layer3_volumetric_overlap_mae` 及各自占比。
