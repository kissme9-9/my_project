# 数据集说明

本项目使用 **Montgomery Set** 肺部 X 光分割数据集，共 138 张胸部 X 光片及左右肺人工标注掩码。

## 数据来源

Montgomery Set 由美国国立卫生研究院（NIH）发布，可从以下渠道获取：

- **官方页面**：https://lhncbc.nlm.nih.gov/publication/pub9931
- **Kaggle 镜像**（如可用）：搜索 "Montgomery X-ray lung segmentation"

## 目录结构

下载后请将数据放在 `data/MontgomerySet/` 下，结构如下：

```
data/MontgomerySet/
├── CXR_png/                  # 138 张胸部 X 光原图 (.png)
└── ManualMask/
    ├── leftMask/             # 左肺掩码 (.png)
    └── rightMask/            # 右肺掩码 (.png)
```

## 伦理与版权

Montgomery Set 为公开数据集，但医学影像涉及伦理与版权。请勿将原始图像二次分发到 Git 仓库（已在 `.gitignore` 中排除）。复现时请从官方渠道自行下载。

## 环境变量

数据路径可通过环境变量覆盖：

```bash
set LUNG_SEG_DATA_DIR=D:\your\path\to\MontgomerySet
```
