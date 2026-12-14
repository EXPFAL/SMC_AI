# -*- coding: utf-8 -*-
"""
人工智能通识课程实践：MNIST 手写数字识别（CNN）
代码按任务书四部分组织，可直接对应报告正文与附录。
"""

from __future__ import annotations

import csv
import os
import platform
import random
from pathlib import Path

# Anaconda 与 PyTorch 并存时避免 OpenMP 重复初始化直接退出
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# 全局配置（对应报告：训练设置 / 超参数最终取值）
# ---------------------------------------------------------------------------
SEED = 42
DATA_ROOT = "./data"
OUTPUT_DIR = Path("./outputs")
FINAL_EPOCHS = 10
TUNE_EPOCHS = 5  # 调参阶段轮次（控制总耗时；最终模型仍用 FINAL_EPOCHS）
FINAL_LR = 1e-3
FINAL_BATCH_SIZE = 64
VAL_RATIO = 0.1  # 从训练集划出验证集，满足“观察验证集变化趋势”


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_matplotlib_font() -> None:
    """Windows 优先中文字体；找不到则回退，避免整段脚本中断。"""
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    for name in candidates:
        try:
            plt.rcParams["font.sans-serif"] = [name]
            fig = plt.figure()
            fig.text(0.5, 0.5, "测试")
            plt.close(fig)
            return
        except Exception:
            continue
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_env(device: torch.device) -> None:
    print("=" * 60)
    print("【运行环境】")
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"设备: {device}")
    print(f"随机种子: {SEED}")
    print(f"操作系统: {platform.platform()}")
    print("=" * 60)


# ===========================================================================
# 一、数据集获取与类别分布分析
# ===========================================================================
def load_mnist():
    """
    数据来源：
      - 官方主页：http://yann.lecun.com/exdb/mnist/
      - 本实验通过 torchvision.datasets.MNIST 自动下载到 ./data/MNIST/raw/

    原始文件组成（IDX 二进制格式）：
      train-images-idx3-ubyte  训练集图像
      train-labels-idx1-ubyte  训练集标签
      t10k-images-idx3-ubyte   测试集图像
      t10k-labels-idx1-ubyte   测试集标签

    读取方式：
      transforms.ToTensor() 将 PIL/ndarray 转为 float 张量，并把像素从 [0,255]
      缩放到 [0,1]；形状由 (28,28) 变为 (1,28,28)，适配 Conv2d 的 NCHW 输入。
    """
    transform = transforms.Compose([transforms.ToTensor()])
    train_full = datasets.MNIST(
        root=DATA_ROOT, train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        root=DATA_ROOT, train=False, download=True, transform=transform
    )
    return train_full, test_set


def analyze_class_distribution(train_full, test_set):
    """统计 0–9 数量与占比，并保存表格与柱状图。"""
    train_counts = np.bincount(train_full.targets.numpy(), minlength=10)
    test_counts = np.bincount(test_set.targets.numpy(), minlength=10)
    train_total = int(train_counts.sum())
    test_total = int(test_counts.sum())

    print("=" * 60)
    print("【一、数据集类别分布】")
    print(f"训练集样本数: {train_total}")
    print(f"测试集样本数: {test_total}")
    print(f"{'类别':<6}{'训练数量':>10}{'训练占比':>12}{'测试数量':>10}{'测试占比':>12}")
    rows = []
    for digit in range(10):
        tr_n = int(train_counts[digit])
        te_n = int(test_counts[digit])
        tr_p = tr_n / train_total
        te_p = te_n / test_total
        print(f"{digit:<6}{tr_n:>10}{tr_p:>11.2%}{te_n:>10}{te_p:>11.2%}")
        rows.append([digit, tr_n, f"{tr_p:.4f}", te_n, f"{te_p:.4f}"])
    print("=" * 60)

    csv_path = OUTPUT_DIR / "class_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["digit", "train_count", "train_ratio", "test_count", "test_ratio"])
        writer.writerows(rows)

    # 柱状图（训练 / 测试）
    x = np.arange(10)
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, train_counts, width, label="训练集")
    ax.bar(x + width / 2, test_counts, width, label="测试集")
    ax.set_xticks(x)
    ax.set_xlabel("数字类别")
    ax.set_ylabel("样本数量")
    ax.set_title("MNIST 各类别样本分布")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "class_distribution.png", dpi=300)
    plt.close(fig)
    print(f"已保存: {csv_path}")
    print(f"已保存: {OUTPUT_DIR / 'class_distribution.png'}")
    return train_counts, test_counts


def split_train_val(train_full, seed: int = SEED):
    """从官方训练集划出验证集，便于调参时观察验证指标趋势。"""
    val_size = int(len(train_full) * VAL_RATIO)
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(train_full, [train_size, val_size], generator=generator)
    print(f"划分后: 训练 {len(train_set)} / 验证 {len(val_set)} / 测试 {len(train_full) and '见测试集'}")
    print(f"实际验证集大小: {len(val_set)}（约占官方训练集 {VAL_RATIO:.0%}）")
    return train_set, val_set


# ===========================================================================
# 二、模型原理与数据适配
# ===========================================================================
class CNN(nn.Module):
    """
    轻量双卷积 CNN：
      输入 (N,1,28,28)
        -> Conv 1x16 k3 + ReLU + MaxPool2
        -> Conv 16x32 k3 + ReLU + MaxPool2
        -> Flatten 到 32*5*5
        -> FC 128 + ReLU
        -> FC 10（对应数字 0–9 的 logits）
    选择 CNN 的原因：MNIST 是空间结构明显的灰度图像，局部卷积能提取笔画边缘，
    比把像素直接展平的逻辑回归/全连接更能利用邻域信息。
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3),  # 26x26
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 13x13
            nn.Conv2d(16, 32, kernel_size=3),  # 11x11
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def make_loaders(train_set, val_set, test_set, batch_size: int):
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    all_true, all_pred = [], []
    total_loss, n_batches = 0.0, 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels_cpu = labels
        labels = labels.to(device)
        logits = model(imgs)
        if criterion is not None:
            total_loss += criterion(logits, labels).item()
            n_batches += 1
        preds = logits.argmax(dim=1).cpu().numpy()
        all_pred.extend(preds)
        all_true.extend(labels_cpu.numpy())
    acc = accuracy_score(all_true, all_pred)
    f1 = f1_score(all_true, all_pred, average="macro")
    avg_loss = total_loss / max(n_batches, 1)
    return {
        "acc": acc,
        "f1": f1,
        "loss": avg_loss,
        "y_true": np.array(all_true),
        "y_pred": np.array(all_pred),
    }


def train_one_run(
    train_set,
    val_set,
    test_set,
    lr: float,
    batch_size: int,
    epochs: int,
    device: torch.device,
    tag: str = "",
):
    """完整训练一次；返回模型与验证/测试指标。"""
    set_seed(SEED)
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_loader, val_loader, test_loader = make_loaders(
        train_set, val_set, test_set, batch_size
    )

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss = running_loss / len(train_loader)
        val_metrics = evaluate(model, val_loader, device, criterion)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_acc": val_metrics["acc"],
                "val_f1": val_metrics["f1"],
                "val_loss": val_metrics["loss"],
            }
        )
        prefix = f"[{tag}] " if tag else ""
        print(
            f"{prefix}Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_acc={val_metrics['acc']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f}"
        )

    test_metrics = evaluate(model, test_loader, device, criterion)
    return model, history, test_metrics


# ===========================================================================
# 三、实验结果与分析
# ===========================================================================
def save_confusion_matrix(y_true, y_pred, path: Path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("MNIST CNN 混淆矩阵")
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return cm


def analyze_confused_pairs(cm: np.ndarray, top_k: int = 5):
    """找出最易混淆的若干类别对（非对角元素）。"""
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            pairs.append((i, j, int(cm[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    print("=" * 60)
    print("【三、易混淆类别（按误判次数降序）】")
    for rank, (true_c, pred_c, cnt) in enumerate(pairs[:top_k], 1):
        print(f"{rank}. 真实 {true_c} -> 预测 {pred_c}: {cnt} 次")
    print("=" * 60)
    return pairs[:top_k]


def report_metrics(test_metrics):
    print("=" * 60)
    print("【三、评价指标】")
    print("选用 Accuracy：直观反映整体判对比例，适合类别近似均衡的 MNIST。")
    print("选用 Macro-F1：对每一类先算 F1 再平均，避免只看整体准确率掩盖少数类差异。")
    print(f"测试集 Accuracy : {test_metrics['acc']:.4f}")
    print(f"测试集 Macro-F1 : {test_metrics['f1']:.4f}")
    print("=" * 60)
    print(classification_report(test_metrics["y_true"], test_metrics["y_pred"], digits=4))


# ===========================================================================
# 四、超参数说明与调参
# ===========================================================================
def run_hyperparameter_search(train_set, val_set, test_set, device: torch.device):
    """
    控制变量法：
      1) 固定 batch_size=64，扫描 learning rate
      2) 固定 lr=1e-3，扫描 batch_size
    记录验证集指标变化，最后再训练最优组合。
    """
    records = []

    print("\n【四、学习率调参】固定 batch_size=64")
    for lr in [1e-2, 1e-3, 1e-4]:
        _, history, test_metrics = train_one_run(
            train_set,
            val_set,
            test_set,
            lr=lr,
            batch_size=64,
            epochs=TUNE_EPOCHS,
            device=device,
            tag=f"lr={lr}",
        )
        best_val = max(history, key=lambda h: h["val_acc"])
        records.append(
            {
                "group": "lr",
                "lr": lr,
                "batch_size": 64,
                "best_val_acc": best_val["val_acc"],
                "best_val_f1": best_val["val_f1"],
                "test_acc": test_metrics["acc"],
                "test_f1": test_metrics["f1"],
            }
        )
        print(
            f"lr={lr} -> best_val_acc={best_val['val_acc']:.4f}, "
            f"test_acc={test_metrics['acc']:.4f}"
        )

    print("\n【四、batch_size 调参】固定 lr=0.001")
    for bs in [16, 64, 256]:
        _, history, test_metrics = train_one_run(
            train_set,
            val_set,
            test_set,
            lr=1e-3,
            batch_size=bs,
            epochs=TUNE_EPOCHS,
            device=device,
            tag=f"bs={bs}",
        )
        best_val = max(history, key=lambda h: h["val_acc"])
        records.append(
            {
                "group": "batch_size",
                "lr": 1e-3,
                "batch_size": bs,
                "best_val_acc": best_val["val_acc"],
                "best_val_f1": best_val["val_f1"],
                "test_acc": test_metrics["acc"],
                "test_f1": test_metrics["f1"],
            }
        )
        print(
            f"batch_size={bs} -> best_val_acc={best_val['val_acc']:.4f}, "
            f"test_acc={test_metrics['acc']:.4f}"
        )

    csv_path = OUTPUT_DIR / "hyperparameter_tuning.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "lr",
                "batch_size",
                "best_val_acc",
                "best_val_f1",
                "test_acc",
                "test_f1",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    # 趋势图：两组实验各画一张
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    lr_rows = [r for r in records if r["group"] == "lr"]
    bs_rows = [r for r in records if r["group"] == "batch_size"]
    axes[0].plot([r["lr"] for r in lr_rows], [r["best_val_acc"] for r in lr_rows], marker="o")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("learning rate")
    axes[0].set_ylabel("best val accuracy")
    axes[0].set_title("学习率 vs 验证准确率")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(
        [r["batch_size"] for r in bs_rows],
        [r["best_val_acc"] for r in bs_rows],
        marker="o",
    )
    axes[1].set_xlabel("batch size")
    axes[1].set_ylabel("best val accuracy")
    axes[1].set_title("batch size vs 验证准确率")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "hyperparameter_trends.png", dpi=300)
    plt.close(fig)

    print(f"已保存: {csv_path}")
    print(f"已保存: {OUTPUT_DIR / 'hyperparameter_trends.png'}")

    # 按验证准确率选最优（同值时优先与 FINAL_* 一致）
    best = max(
        records,
        key=lambda r: (r["best_val_acc"], r["lr"] == FINAL_LR, r["batch_size"] == FINAL_BATCH_SIZE),
    )
    print(
        f"调参建议: lr={best['lr']}, batch_size={best['batch_size']} "
        f"(val_acc={best['best_val_acc']:.4f})"
    )
    return records, best


def save_history_curve(history, path: Path):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, [h["train_loss"] for h in history], label="train_loss")
    ax.plot(epochs, [h["val_loss"] for h in history], label="val_loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("最优配置训练曲线")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ===========================================================================
# 主流程
# ===========================================================================
def main():
    set_seed(SEED)
    setup_matplotlib_font()
    ensure_output_dir()
    device = get_device()
    print_env(device)

    # ----- 一、数据 -----
    train_full, test_set = load_mnist()
    analyze_class_distribution(train_full, test_set)
    train_set, val_set = split_train_val(train_full, SEED)

    # 数据适配说明（打印一次，便于写进报告）
    sample_x, sample_y = train_full[0]
    print("=" * 60)
    print("【二、数据适配】")
    print(f"单样本张量形状: {tuple(sample_x.shape)}  (C,H,W)")
    print(f"像素取值范围: [{sample_x.min().item():.3f}, {sample_x.max().item():.3f}]")
    print(f"标签示例: {int(sample_y)}  (类别 0–9，CrossEntropyLoss 直接使用整数标签)")
    print(f"最终训练设置: epochs={FINAL_EPOCHS}, seed={SEED}, device={device}")
    print("=" * 60)

    # ----- 四、调参（先于最终训练，结论写入报告第四节） -----
    records, suggested = run_hyperparameter_search(train_set, val_set, test_set, device)
    # 最终配置：优先课程常用最优；若调参明显更好则采用建议值
    final_lr = FINAL_LR
    final_bs = FINAL_BATCH_SIZE
    if suggested["best_val_acc"] >= 0.97:
        final_lr = float(suggested["lr"])
        final_bs = int(suggested["batch_size"])

    print(f"\n【最终训练】lr={final_lr}, batch_size={final_bs}, epochs={FINAL_EPOCHS}")
    model, history, test_metrics = train_one_run(
        train_set,
        val_set,
        test_set,
        lr=final_lr,
        batch_size=final_bs,
        epochs=FINAL_EPOCHS,
        device=device,
        tag="final",
    )

    # ----- 三、结果 -----
    report_metrics(test_metrics)
    cm = save_confusion_matrix(
        test_metrics["y_true"],
        test_metrics["y_pred"],
        OUTPUT_DIR / "confusion_matrix.png",
    )
    analyze_confused_pairs(cm, top_k=5)
    save_history_curve(history, OUTPUT_DIR / "final_train_curve.png")

    # 导出最终预测摘要，方便贴报告
    summary_path = OUTPUT_DIR / "final_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"lr={final_lr}\n")
        f.write(f"batch_size={final_bs}\n")
        f.write(f"epochs={FINAL_EPOCHS}\n")
        f.write(f"seed={SEED}\n")
        f.write(f"test_accuracy={test_metrics['acc']:.6f}\n")
        f.write(f"test_macro_f1={test_metrics['f1']:.6f}\n")
        f.write(f"tuning_rows={len(records)}\n")
    print(f"已保存: {OUTPUT_DIR / 'confusion_matrix.png'}")
    print(f"已保存: {OUTPUT_DIR / 'final_train_curve.png'}")
    print(f"已保存: {summary_path}")
    print("实验完成。请将 outputs/ 下图表与 CSV 插入报告对应章节。")


if __name__ == "__main__":
    main()
