# -*- coding: utf-8 -*-
"""Generate final submission DOCX from report text + outputs figures."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
DOCS = ROOT / "docs"
CODE = ROOT / "mnist_cnn_experiment.py"
DEST = DOCS / "实验报告_最终提交版.docx"


def set_run_font(run, name="宋体", size=12, bold=False, western="Times New Roman"):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = western
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_para(doc, text, *, size=12, bold=False, align="left", first_indent=True, space_after=6):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if first_indent:
            pf.first_line_indent = Cm(0.74)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def add_heading_cn(doc, text, level=1):
    # Manual headings to keep Chinese font consistent
    size = {1: 16, 2: 14, 3: 12}.get(level, 12)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run = p.add_run(text)
    set_run_font(run, name="黑体", size=size, bold=True, western="Arial")
    return p


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        set_run_font(run, size=10.5, bold=True)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = table.rows[r_i + 1].cells[c_i]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(val))
            set_run_font(run, size=10.5)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if col_widths:
        for row in table.rows:
            for idx, width in enumerate(col_widths):
                row.cells[idx].width = Cm(width)
    doc.add_paragraph()
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    set_run_font(run, size=10.5)


def add_figure(doc, path: Path, caption: str, width_cm=14.5):
    if not path.exists():
        add_para(doc, f"[缺少图片：{path.name}]", first_indent=False)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption)


def add_code_block(doc, text: str):
    for line in text.splitlines() or [""]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.first_line_indent = Cm(0)
        run = p.add_run(line if line else " ")
        set_run_font(run, name="宋体", size=9, western="Consolas")


def extract_code_snippets():
    src = CODE.read_text(encoding="utf-8")
    snippets = {}

    def between(start_marker, end_marker):
        a = src.find(start_marker)
        b = src.find(end_marker, a + 1)
        if a < 0 or b < 0:
            return ""
        return src[a:b].rstrip() + "\n"

    snippets["data"] = between("def load_mnist", "def split_train_val")
    snippets["model"] = between("class CNN(nn.Module):", "def make_loaders")
    snippets["eval"] = between("def report_metrics", "def run_hyperparameter_search")
    snippets["tune"] = between(
        "def run_hyperparameter_search",
        "def save_history_curve",
    )
    # Keep appendix shorter
    for k, v in list(snippets.items()):
        lines = v.splitlines()
        if len(lines) > 55:
            snippets[k] = "\n".join(lines[:55]) + "\n# ... 其余见 mnist_cnn_experiment.py\n"
    return snippets


def build():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)

    # Cover / title
    add_para(doc, "人工智能通识课程实践环节", size=18, bold=True, align="center", first_indent=False, space_after=12)
    add_para(doc, "实验报告", size=22, bold=True, align="center", first_indent=False, space_after=18)
    add_para(doc, "题目：基于 CNN 的 MNIST 手写数字识别", size=14, align="center", first_indent=False)
    add_para(doc, "模型类型：卷积神经网络（CNN）", size=12, align="center", first_indent=False)
    add_para(
        doc,
        "运行环境：Python 3.13.9，PyTorch 2.15.0+cpu，Windows 11，CPU（随机种子 42）",
        size=12,
        align="center",
        first_indent=False,
    )
    add_para(doc, "配套代码：mnist_cnn_experiment.py", size=12, align="center", first_indent=False, space_after=18)

    # Section 1
    add_heading_cn(doc, "一、数据集获取与类别分布分析", 1)
    add_heading_cn(doc, "（一）数据来源与文件组成", 2)
    add_para(
        doc,
        "本实验使用 MNIST 手写数字数据集。官方主页为 http://yann.lecun.com/exdb/mnist/。"
        "通过 torchvision.datasets.MNIST(root=\"./data\", download=True) 自动下载，原始文件保存在 "
        "./data/MNIST/raw/，主要文件为 IDX 二进制格式：train-images-idx3-ubyte、"
        "train-labels-idx1-ubyte、t10k-images-idx3-ubyte、t10k-labels-idx1-ubyte。"
        "训练集共 60000 张，测试集共 10000 张；每张为 28×28 灰度图，标签为数字 0–9。",
    )

    add_heading_cn(doc, "（二）读取方式", 2)
    add_para(
        doc,
        "IDX 文件由 torchvision 解析。预处理使用 transforms.ToTensor()：将像素从 [0,255] 归一化到 [0,1]，"
        "并把形状由 (28,28) 变为 (1,28,28)，以便送入 Conv2d。关键代码见附录（一）。",
    )

    add_heading_cn(doc, "（三）类别分布统计与分析", 2)
    add_para(doc, "表1给出训练/测试集各类样本数量与占比。", first_indent=True)
    add_caption(doc, "表1  MNIST 训练/测试集类别分布")
    add_table(
        doc,
        ["类别", "训练数量", "训练占比", "测试数量", "测试占比"],
        [
            ["0", "5923", "9.87%", "980", "9.80%"],
            ["1", "6742", "11.24%", "1135", "11.35%"],
            ["2", "5958", "9.93%", "1032", "10.32%"],
            ["3", "6131", "10.22%", "1010", "10.10%"],
            ["4", "5842", "9.74%", "982", "9.82%"],
            ["5", "5421", "9.03%", "892", "8.92%"],
            ["6", "5918", "9.86%", "958", "9.58%"],
            ["7", "6265", "10.44%", "1028", "10.28%"],
            ["8", "5851", "9.75%", "974", "9.74%"],
            ["9", "5949", "9.92%", "1009", "10.09%"],
        ],
    )
    add_para(
        doc,
        "由图1与表1可见：十类样本大体均衡，训练集各类占比约在 9.0%–11.2%，测试集约在 8.9%–11.4%，"
        "无极端长尾。因此整体准确率具有代表性；同时仍采用 Macro-F1，从类别层面补充评估。",
    )
    add_figure(doc, OUT_DIR / "class_distribution.png", "图1  MNIST 各类别样本分布", width_cm=14.0)

    # Section 2
    add_heading_cn(doc, "二、模型原理与数据适配", 1)
    add_heading_cn(doc, "（一）模型选择与原理", 2)
    add_para(
        doc,
        "本实验选择卷积神经网络（CNN）。MNIST 是具有局部空间结构的图像分类任务：相邻像素共同构成笔画与边缘。"
        "卷积层通过局部感受野与权值共享提取这类局部特征；池化层降低分辨率、增强平移鲁棒性；全连接层再完成 "
        "0–9 分类。与把 28×28 直接展平后做逻辑回归相比，CNN 更符合图像的归纳偏置，因此作为本实验模型。",
    )
    add_para(doc, "网络结构如下（代码中 class CNN）：", first_indent=True)
    for line in [
        "输入 (N,1,28,28)",
        "→ Conv2d(1→16, kernel=3) + ReLU + MaxPool2d(2)",
        "→ Conv2d(16→32, kernel=3) + ReLU + MaxPool2d(2)",
        "→ Flatten（32×5×5）",
        "→ Linear(800→128) + ReLU",
        "→ Linear(128→10)（输出各类别 logits）",
    ]:
        add_para(doc, line, first_indent=False, space_after=2)

    add_heading_cn(doc, "（二）数据适配", 2)
    add_para(
        doc,
        "1. 图像：ToTensor 后单样本形状为 (1,28,28)，DataLoader 组 batch 后为 (N,1,28,28)。"
        "2. 标签：整数 0–9，直接作为 CrossEntropyLoss 的类别索引，无需 one-hot。"
        "3. 划分：从官方训练集中按 9:1 划分训练/验证（54000/6000），用于调参观察验证集趋势；"
        "测试集 10000 仅在最终评估使用，避免信息泄漏。",
    )

    add_heading_cn(doc, "（三）训练设置", 2)
    add_caption(doc, "表2  最终训练设置")
    add_table(
        doc,
        ["项目", "取值"],
        [
            ["优化器", "Adam"],
            ["损失函数", "CrossEntropyLoss"],
            ["学习率", "0.001"],
            ["batch_size", "16"],
            ["epochs", "10"],
            ["随机种子", "42"],
            ["设备", "CPU"],
        ],
        col_widths=[4, 10],
    )

    # Section 3
    add_heading_cn(doc, "三、实验结果与分析", 1)
    add_heading_cn(doc, "（一）评价指标与选取理由", 2)
    add_para(
        doc,
        "1. Accuracy（准确率）：正确预测样本数 / 总样本数。定义直观，适合作为主指标；在类别近似均衡的 "
        "MNIST 上能较好反映整体性能。"
        "2. Macro-F1：对每一类分别计算 F1 后取算术平均。可暴露某一类精确率或召回率偏弱的情况，避免只看总分"
        "掩盖类别差异。二者搭配，兼顾整体与类别均衡性。",
    )

    add_heading_cn(doc, "（二）总体结果", 2)
    add_para(
        doc,
        "最终模型（lr=0.001，batch_size=16，epochs=10）在测试集上：Accuracy = 0.9861，Macro-F1 = 0.9858。"
        "训练过程中训练损失持续下降；验证准确率在前若干轮上升，后期略有波动，说明模型已充分拟合且未出现"
        "严重崩溃式过拟合，总体达到可用的识别水平。",
    )
    add_figure(doc, OUT_DIR / "final_train_curve.png", "图2  最优配置训练曲线", width_cm=13.5)
    add_figure(doc, OUT_DIR / "confusion_matrix.png", "图3  测试集混淆矩阵", width_cm=13.5)
    add_para(
        doc,
        "各类别 precision / recall / f1 均较高。相对偏低的是类别 5 的 precision（约 0.941）与类别 6 的 "
        "recall（约 0.964），与下文易混淆分析一致。",
    )

    add_heading_cn(doc, "（三）易混淆类别分析", 2)
    add_para(
        doc,
        "根据混淆矩阵，误判次数最高的三组为：（1）真实 6 → 预测 5：21 次；（2）真实 3 → 预测 5：19 次；"
        "（3）真实 9 → 预测 5：10 次。数字 5 与 6 在开口方向、上半部弧线上相近，手写潦草时易混；"
        "3 与 5 均含连续曲线，局部笔画相似；9 与 5 在部分写法中上环与竖笔组合接近。这些错误集中在形态相近的"
        "数字对，符合视觉直觉，也说明模型仍有依赖全局结构区分相近字形的提升空间。",
    )

    # Section 4
    add_heading_cn(doc, "四、超参数说明与调参", 1)
    add_heading_cn(doc, "（一）超参数列表", 2)
    add_para(
        doc,
        "1. learning rate（学习率）：控制参数更新步长。过大易震荡或不稳定，过小则同轮次内收敛慢。"
        "2. batch_size（批大小）：影响梯度估计噪声与每轮更新次数。过小噪声大但更新频繁；过大梯度更稳但可能"
        "泛化略差，且单步计算更重。",
    )

    add_heading_cn(doc, "（二）调参方法与记录", 2)
    add_para(
        doc,
        "采用控制变量法，调参阶段 epochs=5，以验证集准确率为主要依据。"
        "实验 A：固定 batch_size=64，扫描 lr ∈ {0.01, 0.001, 0.0001}；"
        "实验 B：固定 lr=0.001，扫描 batch_size ∈ {16, 64, 256}。",
    )
    add_caption(doc, "表3  学习率调参（batch_size=64）")
    add_table(
        doc,
        ["lr", "best_val_acc", "test_acc"],
        [
            ["0.01", "0.9818", "0.9849"],
            ["0.001", "0.9877", "0.9896"],
            ["0.0001", "0.9702", "0.9744"],
        ],
    )
    add_caption(doc, "表4  batch_size 调参（lr=0.001）")
    add_table(
        doc,
        ["batch_size", "best_val_acc", "test_acc"],
        [
            ["16", "0.9888", "0.9900"],
            ["64", "0.9877", "0.9896"],
            ["256", "0.9828", "0.9855"],
        ],
    )
    add_figure(doc, OUT_DIR / "hyperparameter_trends.png", "图4  超参数调参趋势", width_cm=14.5)

    add_heading_cn(doc, "（三）变化规律与最终选择", 2)
    add_para(
        doc,
        "学习率方面：0.0001 在相同 5 轮内验证准确率明显偏低（0.9702），收敛偏慢；0.01 可用但低于 0.001；"
        "0.001 验证准确率最高（0.9877），作为学习率最终取值。"
        "批大小方面：在 lr=0.001 下，16 的验证准确率最高（0.9888），64 次之，256 偏低，故最终选择 "
        "batch_size=16。"
        "最终配置为 lr=0.001，batch_size=16，epochs=10，seed=42；终训后测试集 Accuracy=0.9861，"
        "Macro-F1=0.9858。"
        "另需说明：调参短训（5 epoch）时 batch_size=16 的测试准确率可达 0.9900，终训加长到 10 epoch 后"
        "测试准确率为 0.9861，验证集末轮亦略有回落，说明更长训练并不总是单调提升测试表现。",
    )

    # References
    add_heading_cn(doc, "参考文献", 1)
    refs = [
        "[1] LeCun Y, Cortes C, Burges C. The MNIST database of handwritten digits. http://yann.lecun.com/exdb/mnist/",
        "[2] LeCun Y, Bottou L, Bengio Y, et al. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 1998.",
        "[3] PyTorch Documentation. https://pytorch.org/docs/stable/index.html",
        "[4] Pedregosa F, et al. Scikit-learn: Machine Learning in Python. JMLR, 2011.",
    ]
    for r in refs:
        add_para(doc, r, first_indent=False, space_after=4)

    # Appendix with key code
    add_heading_cn(doc, "附录  关键代码", 1)
    snippets = extract_code_snippets()
    add_heading_cn(doc, "（一）数据集获取与类别分布分析部分关键代码", 2)
    add_code_block(doc, snippets.get("data", "# see mnist_cnn_experiment.py"))
    add_heading_cn(doc, "（二）模型原理与数据适配部分关键代码", 2)
    add_code_block(doc, snippets.get("model", "# see mnist_cnn_experiment.py"))
    add_heading_cn(doc, "（三）实验结果与分析部分关键代码", 2)
    add_code_block(doc, snippets.get("eval", "# see mnist_cnn_experiment.py"))
    add_heading_cn(doc, "（四）超参数说明与调参关键代码", 2)
    add_code_block(doc, snippets.get("tune", "# see mnist_cnn_experiment.py"))
    add_para(
        doc,
        "完整可运行脚本见仓库根目录 mnist_cnn_experiment.py。运行：pip install -r requirements.txt；"
        "python mnist_cnn_experiment.py。",
        first_indent=True,
    )

    DEST.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DEST))
    print(f"Wrote {DEST}")


if __name__ == "__main__":
    build()
