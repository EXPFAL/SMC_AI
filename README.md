# SMC_AI · MNIST 手写数字识别（CNN）

人工智能通识课程实践：基于卷积神经网络完成 MNIST 分类，覆盖数据分布、模型训练、指标评估与超参数调参。

## 环境

- Python 3.8+（本机实测 3.13）
- Windows / Linux / macOS
- 有 NVIDIA GPU 时可自动使用 CUDA；否则走 CPU

```bash
pip install -r requirements.txt
```

国内可加速安装 PyTorch（示例：清华源）：

```bash
pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -r requirements.txt
```

## 运行

```bash
python mnist_cnn_experiment.py
```

脚本会自动下载 MNIST，划分训练/验证集，完成学习率与 batch size 调参，并输出最终测试指标。

## 目录结构

```
SMC_AI/
├── mnist_cnn_experiment.py   # 主实验脚本（对应报告附录四段）
├── requirements.txt
├── outputs/                  # 分布图、混淆矩阵、调参表与曲线
└── docs/
    ├── 实验报告_最终提交版.docx  # 含图表的最终提交 Word
    ├── 实验报告.txt              # 报告纯文本版
    ├── 报告底稿.txt              # 撰写提纲与结果备忘
    └── assignment/              # 课程任务书截图
```

重新生成 Word（需 `python-docx`）：

```bash
pip install python-docx
python scripts/build_report_docx.py
```


## 主要结果（本仓库已跑通）

| 项目 | 取值 |
|------|------|
| 模型 | 双层 CNN |
| 最终超参 | lr=0.001, batch_size=16, epochs=10, seed=42 |
| 测试 Accuracy | 0.9861 |
| 测试 Macro-F1 | 0.9858 |

图表与 CSV 见 [`outputs/`](outputs/)。

## 报告章节对应

1. 数据集获取与类别分布 → `load_mnist` / `analyze_class_distribution`
2. 模型原理与数据适配 → `CNN` / DataLoader
3. 实验结果与分析 → Accuracy、Macro-F1、混淆矩阵、易混对
4. 超参数说明与调参 → `run_hyperparameter_search`
