# 基于 Attention U-Net 的肺部 X 光影像分割（全流程闭环）

**GitHub 仓库**：https://github.com/kissme9-9/my_project
**技术栈**：Python, PyTorch, OpenCV, NumPy, Matplotlib

## 1. 项目概览

本项目在仅有 138 张标注数据、纯 CPU 环境的限制下，独立完成从数据预处理、模型训练、推理后处理到多口径评估的医学影像分割完整工作流。最终在严格未见数据上实现了 **Dice 0.9643 / HD95 3.61 px** 的泛化表现，部署版本 Dice 达到 **0.9684**。

## 2. 核心工程与技术细节

- **模型与损失设计**：复现 Attention U-Net，在跳跃连接处引入 Attention Gate，利用解码器语义自动筛选编码器特征，有效抑制心影等背景噪声。针对正负样本不平衡，设计 BCE + Dice 组合损失。
- **数据与训练优化**：设计 Combo 在线数据增强策略（小角度旋转、缩放、弱弹性形变、水平翻转）。引入 `ReduceLROnPlateau` 学习率衰减与早停机制，成功压制了小验证集（20 张）引发的“vdice collapse（指标骤降）”与过拟合。
- **推理与后处理流水线**：采用 **5 折等权集成 + TTA（水平翻转概率平均）** 大幅降低模型方差。后处理阶段，使用形态学开闭运算平滑轮廓，并针对单侧肺/粘连样本编写了**自适应连通域保护逻辑**（面积比 > 10:1 时退化处理），防止极端样本被误切。
- **严谨的多口径评估体系**：修复了 HD95 在全区域计算的严重 Bug（改为仅边界轮廓计算），并通过 `test_metrics.py` 完成单元测试。通过 **“部署口径”**（0.9684）与 **“严格 OOF 口径”**（0.9643）双口径评估，证明了模型的真实泛化能力。

## 3. 核心难点与工程判断（体现排查能力）

- **指标 Bug 定位**：发现 HD95 恒为 0 与边界 Dice 0.88 的矛盾，定位到距离计算范围错误，修复后使边界指标重新具备参考价值。
- **方案否决**：尝试引入 Boundary Loss 提升边界，但实验发现其导致梯度剧烈冲突（HD95 恶化，多次训练崩溃），果断否决该方案，转向集成与增强。
- **增强策略验证**：通过严格 OOF 评估证实，Combo 增强虽使 Dice 微降 0.001，但使 HD95 从 4.74 降至 3.61，Boundary Dice 显著提升，真正实现了“边界质量优先”。

## 4. 最终成果

| 配置 | Dice | HD95 (px) | Boundary Dice |
|---|---|---|---|
| 主配置（综合最优）：基线 5 折集成 + TTA + 形态学 | **0.9684** | **3.00** | 0.8975 |
| 边界优先配置：Combo 5 折集成 + TTA + 形态学 | 0.9681 | **3.00** | **0.9033** |
| 严格 OOF 口径（无泄漏）：Combo strict-OOF + TTA + 形态学 | 0.9643 | 3.61 | 0.8979 |

---

## 项目结构

```
lung_seg/
├── config/                 # 路径与超参配置（paths.py，支持环境变量覆盖）
├── data/
│   └── README.md           # 数据集说明（原始影像不入库）
├── models/
│   └── attention_unet.py   # Attention U-Net 模型架构
├── utils/
│   ├── dataset.py          # 数据集加载（baseline / combo 增强）
│   ├── metrics.py          # Dice / HD95 / 边界 Dice（已修复边界计算）
│   ├── losses.py           # BCE+Dice 组合损失、边界损失
│   └── postprocess.py      # 形态学后处理（自适应连通域）
├── inference.py            # 单图推理（部署配置：5折+TTA+形态学）
├── ensemble_tta.py         # 集成评估 + TTA 概率图缓存 + CSV 导出
├── run_strict_oof.py       # 严格 OOF 评估（无泄漏对照）
├── kfold_train.py          # 5 折交叉验证训练
├── postprocess_eval.py     # 后处理方案消融对比
├── analyze_hard_cases.py   # 困难样本可视化排查
├── boundary_loss_train.py  # 边界损失实验（已否决，保留记录）
├── test_metrics.py         # HD95 单元测试（8 个手工 case）
├── requirements.txt
├── README.md
└── .gitignore
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据：参考 data/README.md 下载 Montgomery Set

# 3. 5 折训练（CPU 环境，约 2 小时）
python kfold_train.py --augment baseline --folds 0,1,2,3,4

# 4. 集成 + TTA 评估（首次运行生成 TTA 缓存，后续秒级复用）
python ensemble_tta.py

# 5. 严格 OOF 评估（无泄漏对照）
python run_strict_oof.py

# 6. 单图推理
python inference.py <your_xray.png> --exp baseline --outdir outputs/
```

## 关键工程特性

- **TTA 概率图缓存**：`ensemble_tta.py` 首次运行后将每个模型的 TTA 概率图保存到 `tta_cache/`，后续调形态学 kernel、换阈值、加消融只需读缓存，无需重跑模型（30 分钟 → 秒级）。
- **HD95 单元测试**：`test_metrics.py` 用手工构造的小掩膜验证 HD95 实现（相同掩膜=0、偏移 1px≈1、嵌套掩膜≠0、空掩膜=inf）。
- **自适应形态学后处理**：连通域策略考虑单侧肺（1 个连通域）和噪点（面积比 > 10:1）异常情况，不硬取 top-2。
- **逐样本 CSV 导出**：每个配置的逐样本指标导出为 CSV，方便 pandas 做配对差异、Wilcoxon 检验。
- **路径可配置**：数据/实验路径通过环境变量 `LUNG_SEG_DATA_DIR` / `LUNG_SEG_EXP_DIR` 覆盖，无硬编码个人路径。

## 模型权重

训练好的 `.pth` 权重（~120 MB/折）不放入 Git 仓库（已被 `.gitignore` 排除）。复现时运行 `kfold_train.py` 重新训练，或联系作者获取。
