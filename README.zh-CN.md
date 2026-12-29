# ThermalGate

**面向跨封装 2.5D/3D-IC 热预测的可信度门控与选择性仿真框架。**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![文档](https://img.shields.io/badge/docs-available-brightgreen)](docs/README.md)

ThermalGate 将 AI 热预测组织为“预测—可信度评估—门控—选择性仿真—反馈”的闭环系统。
目标不是无条件用神经网络替代高保真仿真，而是在控制热点和最坏温度误差的前提下，
尽可能减少高保真仿真调用次数。

## 1. 项目解决什么问题

先进封装和 3D 堆叠芯片需要在设计早期快速评估大量候选结构。高保真热仿真精度高但成本
昂贵，快速模型虽然快，却可能在新封装、新材料或新冷却条件下静默失效。

ThermalGate 回答四个问题：

1. 如何快速预测温度场和热点？
2. 什么时候可以直接相信模型？
3. 有限仿真预算应该用在哪些候选上？
4. 如何利用仿真标签持续改进模型和门控？

![ThermalGate 框架](assets/framework_thermalgate.png)

![ThermalGate 研究闭环](assets/thermal_gate_framework.png)

## 2. 主要结果

### 2.1 S4/S5 模型对比（2.5D 跨封装）

| 模型 | S4 MAE | S4 ETmax | S5 零样本 MAE | S5 ETmax | S5 Top50 | Failure AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| RFF 集成 | 3.9324 | 4.5839 | 24.0634 | 32.4558 | 25.2877 | 0.6880 |
| U-Net ×3 | 0.8296 | 0.6335 | **18.4440** | **25.6286** | **19.4241** | **0.9035** |
| U-FNO | **0.7213** | **0.5351** | 27.5360 | 34.4328 | 29.0797 | 0.8547 |

- S4 同分布上 U-FNO 最好；S5 跨封装零样本上 U-Net 集成最好。
- U-FNO 的 S5 误差主要是系统偏差，不是随机噪声（Case 11 偏差占 MSE 的 91.2%）。
- S4/S5 特征相关性发生反转（log 总功率与封装高度：+0.630 → -0.902），源域捷径失效。
- U-FNO 的 TTA Std 与 S5 误差几乎不相关（Spearman ~0.048），不能单独作为可信度。
- 仅 10 个目标标签的逐 case 仿射校准将 U-FNO holdout MAE 从 27.605 K 降到 5.321 K。

### 2.2 S1 三维模型

模型命名和训练方法见 [`models/README.md`](models/README.md)。

| 模型 | MAE (K) | RMSE (K) | MaxAE (K) | P95 (K) | ETmax (K) | Top50 (K) | 越限率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A | 0.4434 | 0.6316 | 19.6931 | 0.7662 | 0.5911 | 0.4632 | 23.94% |
| Model B | 0.2686 | 0.4127 | 17.4550 | 0.4747 | 0.3274 | 0.2780 | 7.55% |
| Model C (seed 0) | 0.2675 | 0.4124 | **16.7812** | 0.4712 | 0.3217 | 0.2719 | **6.95%** |
| **Model C ×3 集成** | **0.2664** | **0.3847** | 17.1100 | **0.4702** | **0.3109** | **0.2648** | 7.10% |

最终主模型为 **Model C ×3 集成**：三个 Model C 成员（seed 0/1/2）预测场等权平均。
Model C (seed 0) 为最佳单模型；Model D 与 Model E 为负面消融（见 `models/` 与
`results/README.md`）。

### 2.3 S1 ThermalGate 门控

| Gate | 接受率 | 仿真节省 | 接受 MAE | 接受越限率 | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Model B combined | 42.24% | 57.76% | 0.1680 K | 3.82% | 0.6405 |
| Model C (seed 0) combined | 42.85% | 57.15% | 0.1708 K | 3.54% | 0.6439 |
| **Model C ×3 combined** | **41.65%** | **58.35%** | **0.1648 K** | **3.49%** | **0.6461** |
| Random matched | 41.65% | 58.35% | --- | 7.16% ± 0.40% | --- |

Conformal 90%/95% 体素覆盖率：**90.19% / 95.04%**；Failure AUROC 95% CI：
**[0.6218, 0.6738]**。门控消融、逐 case 门控、预算与反馈结果见
[`results/README.md`](results/README.md)。

## 3. 项目结构

```text
.
├── thermal_gate/          # 核心包：模型、门控、选择性仿真、Demo
├── scripts/               # 数据预处理、训练、评测、门控、分析脚本
├── configs/               # 可复现实验配置
├── models/                # 模型总览、训练方法、模型卡
├── data/                  # 数据内容、来源与使用方式（不含数据文件）
├── results/               # 结果整理说明、结果图、结果 JSON
│   ├── README.md
│   ├── figures/           # 结果图
│   └── json/              # 机器可读结果摘要
├── assets/                # 项目框架图
├── docs/                  # Schema 与复现指南
├── tests/                 # 单元与集成测试
├── checkpoints/           # 本地模型权重（git 忽略）+ README
├── .github/               # CI 与 Issue / PR 模板
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── LICENCE
├── NOTICE.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CHANGELOG.md
├── CITATION.cff
├── README.md
└── README.zh-CN.md
```

### 目录与文件作用

| 路径 | 作用 |
|---|---|
| `README.md` / `README.zh-CN.md` | 项目总览、结构、结果与使用说明（英文 / 中文）。 |
| `LICENSE` | MIT 许可证。 |
| `NOTICE.md` | 第三方许可证与来源声明。 |
| `CONTRIBUTING.md` | 贡献指南。 |
| `CODE_OF_CONDUCT.md` | 行为准则。 |
| `SECURITY.md` | 安全问题 / 漏洞报告方式。 |
| `CHANGELOG.md` | 版本变更记录。 |
| `CITATION.cff` | 软件引用元数据。 |
| `pyproject.toml` | 打包 / 构建元数据、依赖与 lint 配置。 |
| `requirements.txt` / `requirements-dev.txt` | 运行时 / 开发依赖列表。 |
| `.gitignore` | 不纳入版本管理的文件与目录。 |
| `.github/workflows/ci.yml` | CI：测试、lint、打包。 |
| `.github/PULL_REQUEST_TEMPLATE.md` | 拉取请求模板。 |
| `.github/ISSUE_TEMPLATE/bug_report.md` | Bug 报告模板。 |
| `.github/ISSUE_TEMPLATE/feature_request.md` | 功能请求模板。 |
| `thermal_gate/` | 核心 Python 包（见下表）。 |
| `scripts/` | 命令行入口（见下表）。 |
| `configs/` | 实验配置：`s1_3dunet_finetune.yaml`（Model B 课程）、`s1_hsoc_targeted.yaml`（Model D）、`s1_eval.yaml`（单模型评测）、`s4_ufno.yaml` / `s4_unet.yaml`（2.5D 源域训练）。 |
| `models/` | `README.md` + 模型卡 `model_a.md`、`model_b.md`、`model_c_seed0/1/2.md`、`model_d.md`、`model_e.md`。 |
| `data/` | 仅 `README.md`：数据内容、来源、许可证、划分与使用方式。 |
| `results/` | `README.md`（结果表）、`figures/`（14 张结果图）、`json/`（12 个结果摘要）。 |
| `assets/` | `framework_thermalgate.png`（框架总览）、`thermal_gate_framework.png`（研究闭环）。 |
| `docs/` | `README.md`（文档索引）、`REPRODUCTION.md`（复现命令）、`s1_schema.md`（`s1-3d-v1` schema）。 |
| `tests/` | `test_core.py`、`test_advanced_experiments.py`、`test_chiptherm_pipeline.py`、`__init__.py`（21 项测试）。 |
| `checkpoints/` | `README.md` + 本地模型权重（git 忽略）：`model_b.pt`、`model_c_seed0.pt`、`model_c_seed1.pt`、`model_c_seed2.pt`、`model_e.pt`。 |

#### `thermal_gate/` 核心包

| 文件 | 作用 |
|---|---|
| `core.py` | 核心选择性仿真闭环：样本、预测、风险分数、门控标定、选样与指标。 |
| `app.py` | 合成 ThermalGate demo 的无依赖网页 UI / API。 |
| `index.html` | Demo 前端页面。 |
| `chiptherm_model.py` | ChipTherm 参考模型使用的 ThermalU-Net 架构。 |
| `chiptherm_pipeline.py` | ChipTherm 预训练与可信门控流水线。 |
| `advanced_experiments.py` | 高级门控 / 选择性仿真 / 反馈实验。 |
| `real_pipeline.py` | 轻量 OpenTherm S4/S5 代理与选择性仿真流水线。 |
| `week2_diagnosis.py` | 基于缓存 S5 预测的跨封装误差诊断。 |
| `__init__.py` | 包初始化。 |

#### `scripts/` 入口脚本

| 文件 | 作用 |
|---|---|
| `prepare_s1_dataset.py` | 将 OpenTherm S1 统一为 `s1-3d-v1` schema。 |
| `train_s1_3dunet.py` | 从零训练 Model A（3D residual U-Net）。 |
| `finetune_s1_3dunet.py` | 微调 Model B / Model C / 负面消融。 |
| `evaluate_s1_3dunet.py` | 在 S1 上评测单个模型 checkpoint。 |
| `analyze_s1_eval.py` | 逐样本 / 逐 case 误差分析与最坏热图。 |
| `build_s1_thermalgate.py` | 基于 S1 模型构建无标签 ThermalGate。 |
| `day1_s1_thermalgate.py` | 协议、标定、风险—覆盖率、门控消融、逐 case、Conformal、延迟。 |
| `day2_best_s1_thermalgate.py` | Model C (seed 0) 的二期预算曲线与反馈消融。 |
| `day2_s1_thermalgate.py` | Legate 基线 + Model B checkpoint 集成负面消融。 |
| `evaluate_three_seed.py` | 评测 Model C ×3 集成（门控、Conformal、AUROC）。 |
| `benchmark_opentherm_gpu.py` | GPU 上 OpenTherm UNet / UFNO 训练速度基准。 |
| `compare_trained_models.py` | 在 S4/S5 上对比 RFF、U-Net ×3、U-FNO。 |
| `export_official_predictions.py` | 用官方数据提供器 / 布局导出预测。 |
| `export_trained_predictions.py` | 将 UNet / UFNO 预测导出为统一 NPZ 缓存。 |
| `diagnose_cross_level.py` | S4 → S5 OOD 诊断与适配预算。 |
| `run_demo.py` | 启动合成 ThermalGate demo。 |
| `run_real_pipeline.py` | 运行 OpenTherm 真实流水线。 |
| `run_chiptherm_pipeline.py` | 运行 ChipTherm 流水线。 |
| `train_ufno_s1_s2.sh` | U-FNO / U-Net 源域训练启动脚本。 |
| `README.md` / `__init__.py` | 脚本索引 / 包初始化。 |

#### 本地保留（被 `.gitignore` 忽略）

- `checkpoints/*.pt` — 本地模型权重（见 `checkpoints/README.md`），不 push。
- `paper/` — 本地手稿源码与编译 PDF，不属于仓库内容。

## 4. 数据

数据不随仓库分发。完整说明（内容、来源、许可证、划分、使用方式）见
[`data/README.md`](data/README.md)。

| 数据 | 样本量 | 用途 |
|---|---:|---|---|
| OpenTherm S2–S5 | 50,000 | 2.5D 布局 / 材料 / 冷却 / 跨封装 OOD |
| OpenTherm S1 稳态 | 32,000 | 3D-IC 固定设计热任务 |
| OpenTherm S1 瞬态 | 13,000 | 后续瞬态扩展 |

来源：

- https://github.com/Day333/OpenTherm
- https://huggingface.co/datasets/day3/IC-ThermBench-S2-S5
- https://huggingface.co/datasets/day3/thermal-l1-staging

## 5. 模型

见 [`models/README.md`](models/README.md) 与 [`models/`](models/) 下的模型卡。模型权重
不提交到仓库；从模型托管平台（Hugging Face / ModelScope）下载到 `checkpoints/`
（见 `checkpoints/README.md`）。

| 名称 | 训练方法 | 角色 |
|---|---|---|
| Model A | 3D residual U-Net 从零训练：100 epochs，masked MSE/L1 + hotspot 损失。 | 基线 |
| Model B | Model A + 35 epochs 组合 mask 微调（hotspot、梯度、HS_OC 顶层加权、课程式）。 | 预热父模型 |
| Model C (seed 0/1/2) | Model B + 5 epochs 温和 HS_OC replay 微调：LR 8e-6，HS_OC replay 2×，无困难挖掘。 | Model C (seed 0)：最佳单模型 |
| Model C ×3 集成 | 三个 Model C 成员等权平均。 | **最终主模型** |
| Model D | 仅 HS_OC 的针对性微调（负面消融：灾难性遗忘）。 | 负面消融 |
| Model E | 从 Model C 继续短周期微调（负面消融：HS_OC ETmax/MaxAE 变差）。 | 负面消融 |

## 6. 结果与图表

- [`results/README.md`](results/README.md)：完整结果表与分析。
- [`results/figures/`](results/figures/)：结果图（risk--coverage、门控消融、Conformal
  覆盖、失败案例、预算曲线、反馈消融、跨层 OOD 诊断、逐 case 误差、最坏热图等）。
- [`results/json/`](results/json/)：机器可读的结果摘要。
- [`assets/`](assets/)：项目框架图。

## 7. 安装

```bash
git clone https://github.com/huyan2023/ThermalGate.git
cd ThermalGate
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Windows：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## 8. 快速开始

### 8.1 运行 Demo

```bash
thermal-gate-demo --port 8000
```

或：

```bash
python scripts/run_demo.py --port 8000
```

### 8.2 运行测试

```bash
pytest
```

### 8.3 统一 S1 数据

```bash
python scripts/prepare_s1_dataset.py \
  --source data/S1/thermal_steady \
  --output data/S1/s1_unified \
  --size 64 --depth 4
```

### 8.4 训练 Model A（基线）

```bash
python scripts/train_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --output checkpoints/model_a \
  --device cuda --batch-size 32 --epochs 100
```

### 8.5 微调 Model B 与 Model C

```bash
# Model B（组合 mask 微调）
python scripts/finetune_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --init checkpoints/model_a/best_model.pt \
  --output checkpoints/model_b \
  --device cuda --epochs 35 --lr 3e-4

# Model C（seed 0；成员用 --seed 1 / --seed 2）
python scripts/finetune_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --init checkpoints/model_b/best_model.pt \
  --output checkpoints/model_c_seed0 \
  --device cuda --epochs 5 --lr 8e-6 --hs-oc-replay 2 --seed 0
```

### 8.6 评测

```bash
python scripts/evaluate_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/model_c_metrics.json \
  --device cuda --batch-size 32
```

### 8.7 门控、Conformal、风险—覆盖率、逐 case、延迟

```bash
python scripts/day1_s1_thermalgate.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/thermalgate/model_c \
  --device cuda
```

### 8.8 预算曲线与反馈消融

```bash
python scripts/day2_best_s1_thermalgate.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/thermalgate/model_c_phase2 \
  --device cuda
```

### 8.9 Model C ×3 集成（最终主模型）

```bash
python scripts/evaluate_three_seed.py \
  --data-root data/S1/s1_unified \
  --checkpoints checkpoints/model_c_seed0/best_model.pt \
                 checkpoints/model_c_seed1/best_model.pt \
                 checkpoints/model_c_seed2/best_model.pt \
  --output out/s1_eval/thermalgate/model_c_ensemble \
  --device cuda --batch-size 8
```

完整复现命令见 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)，配置见
[`configs/`](configs/)。

## 9. 训练策略

1. **Model A** — 3D residual U-Net 从零训练（100 epochs）。
2. **Model B** — 组合 mask 微调（35 epochs）：mask loss + hotspot + 梯度 +
   HS_OC 顶层加权 + 课程式训练。
3. **Model C** — 温和 HS_OC replay 微调（5 epochs，LR 8e-6，HS_OC replay 2×，
   无困难挖掘）；seed 0/1/2；等权平均得到 Model C ×3 集成。
4. **负面消融** — Model D（仅 HS_OC 强微调；灾难性遗忘）与 Model E（继续训练；
   HS_OC ETmax/MaxAE 变差）。

## 10. 经验总结

1. **先固定 Schema，再扩大训练。** 不同网格、层数、单位和轴序会主导误差。
2. **使用有效层掩码。** 补零层不得进入训练损失或评测指标。
3. **把平均误差与热点误差分开。** 低 MAE 可以与高 ETmax/Top50 同时存在。
4. **不要只信任一种不确定性。** TTA 分歧与 OOD 误差可能弱相关，需要组合风险。
5. **按封装族评测。** 随机样本划分可能掩盖跨封装失效。
6. **谨慎使用困难样本。** 动态挖掘提升最坏 case，但可能过拟合小样本。
7. **把互补损失放进同一轮训练。** Masked loss、hotspot、梯度、层权重与困难挖掘
   针对不同误差源。
8. **谨慎做针对性微调。** 温和 replay 有效；仅针对封装的强训练（Model D）会灾难性遗忘。
9. **谨慎做集成。** 弱 checkpoint 等权集成会拖累强模型；同一好配方的三种子集成
   （Model C ×3）有效。

## 11. 后续路线

- [x] S4/S5 模型对比
- [x] ThermalGate 门控与选择性仿真
- [x] 跨层 OOD 诊断
- [x] S1 统一 Schema 与 3D U-Net 基线
- [x] 组合 mask 微调（Model B）
- [x] 温和 HS_OC replay 微调（Model C，最佳单模型）
- [x] 三种子微调集成（Model C ×3，最终主模型）
- [x] 三维 ThermalGate 评测（TTA + OOD 代理 + 门控 + 选择性仿真）
- [x] Conformal 校准与 Failure AUROC
- [ ] TSV/TIM/微凸点结构变化数据
- [ ] 高保真与实测验证

## 12. 许可证

代码采用 [MIT License](LICENSE)。第三方代码和数据保留原许可证，详见
[NOTICE.md](NOTICE.md)。

## 13. 免责声明

ThermalGate 是研究框架。模拟器标签不是实测硅片温度。本项目不能替代签核级热分析、
可靠性验证或实验验证。
