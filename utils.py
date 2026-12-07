
# utils.py
# DARF-Net 项目通用工具

import os
import random
import numpy as np
import torch


def set_seed(seed=42):
    """设置随机种子，尽量保证实验可复现。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calculate_accuracy(predictions, labels):
    """计算分类准确率。"""

    if len(labels) == 0:
        return 0.0

    predictions = torch.as_tensor(predictions)
    labels = torch.as_tensor(labels)

    return (
        (predictions == labels).float().mean().item()
    )


def calculate_classification_metrics(
    labels,
    predictions,
    num_classes
):
    """
    计算总体准确率、宏平均精确率、召回率和 F1 值。

    返回的指标适合用于多类别分类实验。
    """

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix
    )

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    if len(labels) == 0:
        raise ValueError("评估标签为空。")

    if len(labels) != len(predictions):
        raise ValueError("预测结果与真实标签数量不一致。")

    class_labels = list(range(num_classes))

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),
        "macro_precision": precision_score(
            labels,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            labels,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            labels,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=class_labels
        )
    }


def ensure_dir(path):
    """目录不存在时自动创建。"""

    os.makedirs(path, exist_ok=True)
    return path


def count_images(folder):
    """递归统计目录中的常见图像文件数量。"""

    extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp", ".tif", ".tiff"
    }

    if not os.path.isdir(folder):
        return 0

    count = 0

    for root, _, files in os.walk(folder):
        for filename in files:
            if os.path.splitext(filename)[1].lower() in extensions:
                count += 1

    return count


if __name__ == "__main__":
    print("DARF-Net 工具函数测试")

    print("当前设备：", (
        "CUDA" if torch.cuda.is_available()
        else "CPU"
    ))

    print(
        "示例准确率：",
        calculate_accuracy(
            [0, 1, 2, 2],
            [0, 1, 1, 2]
        )
    )
